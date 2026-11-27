import numpy as np
import pandas as pd


class GroupEstimate(object):
    '''
    Estimate a continuous value from the group (combination of categories)
    an observation falls into.

    After fitting, the model keeps only one summary value per group (and per
    `default_category` group, if given). It does not store `X` or `y`.

    Parameters
    ----------
    estimate : {"mean", "median"}, optional
        How to summarize `y` within each group, by default "mean".
    '''

    ESTIMATES = ("mean", "median")

    def __init__(self, estimate="mean"):
        if estimate not in self.ESTIMATES:
            raise ValueError(f"estimate must be one of {self.ESTIMATES}, "
                             f"not {estimate!r}.")
        self.estimate = estimate

    @staticmethod
    def _key(group):
        # groupby gives tuples for several columns but plain values for one;
        # use tuples everywhere so lookups work the same way
        return group if isinstance(group, tuple) else (group,)

    def _summarize(self, data, columns):
        '''Return {group tuple: estimate of y} for the given columns.'''
        grouped = data.groupby(columns, observed=True)["__y__"]
        summary = grouped.agg(self.estimate)
        return {self._key(group): float(value)
                for group, value in summary.items()}

    def fit(self, X, y, default_category=None):
        '''
        Learn the `estimate` of `y` for each combination of categories in `X`.

        Parameters
        ----------
        X : pandas.DataFrame
            Categorical columns. Rows with a missing category are left out of
            the groups.
        y : array-like
            Continuous values, one per row of `X`, with no missing values.
        default_category : str, optional
            A column of `X`. When a combination of categories wasn't seen in
            fitting, `predict` falls back to the estimate for this column's
            category alone.

        Returns
        -------
        GroupEstimate
            The fitted model (self), so calls can be chained.
        '''
        X = pd.DataFrame(X)
        y = np.asarray(y, dtype=float)

        if y.ndim != 1:
            raise ValueError("y must be 1-dimensional.")
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)} "
                             "values; they must be the same length.")
        if np.isnan(y).any():
            raise ValueError("y must not have missing values.")
        if default_category is not None and default_category not in X:
            raise ValueError(f"default_category {default_category!r} is not "
                             f"a column of X: {list(X.columns)}.")

        # A temporary combined DataFrame; only the summaries are kept
        data = X.reset_index(drop=True).assign(__y__=y)

        self.columns_ = list(X.columns)
        self.group_estimates_ = self._summarize(data, self.columns_)

        self.default_category_ = default_category
        if default_category is None:
            self.default_estimates_ = None
        else:
            self.default_estimates_ = {
                group[0]: value for group, value
                in self._summarize(data, [default_category]).items()}

        return self

    def _as_rows(self, X_):
        '''Turn a DataFrame, list of lists or single row into a 2-D array.'''
        if isinstance(X_, pd.DataFrame):
            if set(self.columns_) <= set(X_.columns):
                X_ = X_[self.columns_]
            return X_.to_numpy(dtype=object)

        rows = np.asarray(X_, dtype=object)
        if rows.ndim == 1:
            # One column of observations, or a single observation
            if len(self.columns_) == 1:
                rows = rows.reshape(-1, 1)
            else:
                rows = rows.reshape(1, -1)
        return rows

    def predict(self, X_):
        '''
        Return the estimate of `y` for each observation's group.

        Parameters
        ----------
        X_ : pandas.DataFrame or array-like
            Observations with the same columns (in the same order) as the `X`
            used in `fit`.

        Returns
        -------
        numpy.ndarray
            One estimate per observation. Groups that weren't seen in fitting
            are NaN, unless a `default_category` fills them in.
        '''
        if not hasattr(self, "group_estimates_"):
            raise RuntimeError("Call fit() before predict().")

        rows = self._as_rows(X_)
        if rows.shape[1] != len(self.columns_):
            raise ValueError(f"Each observation needs {len(self.columns_)} "
                             f"values: {self.columns_}.")

        if self.default_category_ is not None:
            default_index = self.columns_.index(self.default_category_)

        predictions = []
        n_missing = n_filled = 0
        for row in rows:
            value = self.group_estimates_.get(tuple(row))
            if value is None:
                n_missing += 1
                if self.default_category_ is not None:
                    value = self.default_estimates_.get(row[default_index])
                    if value is not None:
                        n_filled += 1
            predictions.append(np.nan if value is None else value)

        if n_missing:
            message = (f"{n_missing} observation(s) fell into groups that "
                       "were missing from the training data")
            if self.default_category_ is not None:
                message += (f"; {n_filled} filled in using "
                            f"{self.default_category_!r} alone")
            print(message + ".")

        return np.array(predictions, dtype=float)

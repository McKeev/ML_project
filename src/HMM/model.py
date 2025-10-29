"""
File Name: model.py
Author: Cedric McKeever
Date: 2025-10-20
Description:
Main file for Hidden Markov Model (HMM) implementation.
"""

# ----------------------------------------------------------------------------
# ============================== IMPORTS =====================================
# ----------------------------------------------------------------------------


# First Party Imports
import datetime as dt
# Third Party Imports
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler
from hmmlearn import hmm
# Local Imports
from src.HMM.features import features_df
from src.vol import backtest_target
import src.utils as utils

# Setup logger
logger = utils.setup_logger(__name__)


# ----------------------------------------------------------------------------
# ============================= CONSTANTS ====================================
# ----------------------------------------------------------------------------


_DIR_ = utils.ROOT / 'src' / 'HMM'


# ----------------------------------------------------------------------------
# ============================== CLASSES =====================================
# ----------------------------------------------------------------------------


class WeightedScaler:
    """
    StandardScaler wrapper with optional per-feature weights.
    Scales each feature to mean=0, std=1, then multiplies by given weights.
    """
    def __init__(self, feature_cols, feature_weights=None):
        self.scaler = StandardScaler()
        self.feature_cols = feature_cols
        self.feature_weights = (
            np.array(feature_weights, dtype=float)
            if feature_weights is not None
            else np.ones(len(feature_cols))
        )

    def fit(self, X):
        self.scaler.fit(X)
        return self

    def transform(self, X):
        X_scaled = self.scaler.transform(X)
        return X_scaled * self.feature_weights

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def get_params(self):
        return {"mean_": self.scaler.mean_,
                "scale_": self.scaler.scale_,
                "weights": self.feature_weights}


class HMMRegimePredictor:
    """
    Hidden Markov Model for regime prediction with strict no-leakage design.
    Uses HMM to discover latent market regimes and predict next week's regime.

    Attributes
    ----------
    n_regimes : int
        Number of hidden states (regimes)
    covariance_type : str
        'full', 'diag', 'spherical', or 'tied'
    scaler : StandardScaler
        Scaler for feature normalization
    hmm_model : hmm.GaussianHMM
        Fitted HMM model
    feature_cols : list[str]
        List of feature column names
    train_X : np.ndarray
        Training feature data
    train_X_scaled : np.ndarray
        Scaled training feature data
    test_X : np.ndarray
        Testing feature data
    train_dates : pd.DatetimeIndex
        Training data dates
    test_dates : pd.DatetimeIndex
        Testing data dates
    train_regimes : pd.DataFrame
        DataFrame indexed by training dates with features and their
        corresponding decoded regimes.
    regime_characteristics : dict
        Characteristics of each discovered regime. See _analyze_regimes() for
        details. Structure:
        {regime_id: {feature_name: {'mean': value, 'std': value}, ...}, ...}
    regime_multipliers : dict
        Dictionary mapping regime IDs to respective multipliers.
        e.g., {0: 1.5, 1: 1, 2: 0.5} means regime 0 is most attractive (as it
        takes the most risk).
    """

    def __init__(
        self,
        n_regimes: int = 3,
        covariance_type: str = 'full',
        logger_level: str = 'INFO',
    ):
        """
        Parameters
        ----------
        n_regimes: int
            Number of hidden states (regimes)
        covariance_type: str
            'full', 'diag', 'spherical', or 'tied'
        """
        self.logger = logger.getChild(self.__class__.__name__)
        self.logger.setLevel(logger_level.upper())

        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.scaler = None
        self.hmm_model = None
        self.feature_cols = None
        self.train_X = None
        self.train_X_scaled = None
        self.test_X = None
        self.train_dates = None
        self.test_dates = None
        self.train_regimes = None
        self.regime_characteristics = None
        self.regime_multipliers = None

    def prepare_data(
        self,
        df,
        test_start_date=utils.TEST_WINDOW[0],
    ):
        """
        Prepare train/test sets maintaining temporal order.

        Stores train/test splits as instance attributes for use in subsequent
        methods.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with features (indexed by Date)
        test_start_date : datetime, optional
            Start date for test set. Default is TEST_WINDOW[0].

        Returns
        -------
        self : HMMRegimePredictor
            Returns self for method chaining.

        Notes
        -----
        Sets the following instance attributes:
            - train_X : ndarray, shape (n_train, n_features)
            - test_X : ndarray, shape (n_test, n_features)
            - train_dates : pd.DatetimeIndex
            - test_dates : pd.DatetimeIndex
            - feature_cols : list of str
        """
        df = df.copy()

        # Feature columns - all available features
        self.feature_cols = list(df.columns)
        self.logger.info(f"Using features: {self.feature_cols}")

        # Split by date
        train_df = df[df.index < test_start_date].copy()
        test_df = df[df.index >= test_start_date].copy()

        self.logger.info(
            f"Training set: {train_df.index[0]} to {train_df.index[-1]} "
            f"({len(train_df)} weeks)"
        )

        self.logger.info(
            f"Test set: {test_df.index[0]} to {test_df.index[-1]} "
            f"({len(test_df)} weeks)"
        )

        train_X = train_df[self.feature_cols].values
        test_X = test_df[self.feature_cols].values
        train_dates = train_df.index
        test_dates = test_df.index

        # Handle NaNs (should be redundant)
        if np.isnan(train_X).any() or np.isnan(test_X).any():
            self.logger.warning(
                "NaN values detected. Filling with forward fill then 0."
            )
            train_X = pd.DataFrame(
                train_X, columns=self.feature_cols
            ).fillna(method='ffill').fillna(0).values
            test_X = pd.DataFrame(
                test_X, columns=self.feature_cols
            ).fillna(method='ffill').fillna(0).values

        self.train_X, self.test_X, self.train_dates, self.test_dates = (
            train_X, test_X, train_dates, test_dates
        )

        return self

    def fit(
        self,
        n_iter=100,
        random_restarts=5,
        emphasize: dict[str, float] | None = None
    ):
        """
        Fit HMM on training data only.

        Uses train_X and train_dates stored from prepare_data().

        Parameters
        ----------
        n_iter : int, optional
            Max iterations for EM algorithm. Default is 100.
        random_restarts : int, optional
            Number of random initializations (pick best). Default is 10.
        emphasize : dict[str, float] or None, optional
            Dictionary mapping feature names to weight multipliers.
            Features are first standardized (mean=0, std=1), then
            multiplied by their respective weights. Higher weights increase
            the feature's influence on regime detection. For example,
            {'LRET': 2.0, 'VIX': 1.5} doubles the importance of returns
            and increases VIX importance by 50%. Features not specified
            receive weight=1.0. Default is None (all features weighted
            equally).

        Returns
        -------
        self : HMMRegimePredictor
            Returns self for method chaining.

        Raises
        ------
        ValueError
            If all HMM fitting attempts fail.
        """
        if self.train_X is None or self.train_dates is None:
            raise ValueError(
                "Training data not prepared. Please run prepare_data() first."
            )

        # Scale features with custom weights if provided
        self.feature_weights = np.ones(len(self.feature_cols))
        if emphasize:
            for col, weight in emphasize.items():
                if col in self.feature_cols:
                    self.feature_weights[self.feature_cols.index(col)] = weight
                else:
                    self.logger.error(
                        f"Feature '{col}' not found in feature columns."
                    )
        self.scaler = WeightedScaler(
            feature_cols=self.feature_cols,
            feature_weights=self.feature_weights
        )

        # Scale features using training data only
        self.train_X_scaled = self.scaler.fit_transform(self.train_X)

        self.logger.info(
            f"Fitting Gaussian HMM with {self.n_regimes} regimes..."
        )
        self.logger.debug(
            f"Using {random_restarts} random restarts to avoid local optimal.."
        )

        best_model = None
        best_score = -np.inf

        for restart in range(random_restarts):
            # Initialize HMM
            model = hmm.GaussianHMM(
                n_components=self.n_regimes,
                covariance_type=self.covariance_type,
                n_iter=n_iter,
                random_state=42 + restart,
                verbose=False
            )

            try:
                model.fit(self.train_X_scaled)
                score = model.score(self.train_X_scaled)

                if score > best_score:
                    best_score = score
                    best_model = model

            except Exception as e:
                self.logger.warning(f"Restart {restart+1} failed: {e}")
                continue

        if best_model is None:
            raise ValueError("All HMM fitting attempts failed")

        self.hmm_model = best_model
        self.logger.info(f"Best model log-likelihood: {best_score:.2f}")

        # Decode training regimes to understand characteristics
        train_regimes = self.hmm_model.predict(self.train_X_scaled)

        # Create train regimes DataFrame
        train_regimes_df = pd.DataFrame(
            self.train_X, columns=self.feature_cols, index=self.train_dates
        )
        train_regimes_df['Regime'] = train_regimes
        self.train_regimes = train_regimes_df

        self.analyze_regimes(verbose=False)

        return self

    def fit_dynamic(
        self,
        n_iter=100,
        random_restarts=5,
        transition_prob=0.3,
        freeze_transitions=False,
        emphasize: dict[str, float] | None = None
    ):
        """
        Fit HMM with initialization encouraging more frequent regime switching.

        This method initializes the transition matrix with higher off-diagonal
        probabilities, making the model more susceptible to regime changes.
        Useful for capturing dynamic market conditions with frequent shifts.

        Parameters
        ----------
        n_iter : int, optional
            Max iterations for EM algorithm. Default is 100.
        random_restarts : int, optional
            Number of random initializations (pick best). Default is 5.
        transition_prob : float, optional
            Probability of transitioning to each other regime. Must be
            between 0 and 1/(n_regimes-1). Higher values encourage more
            regime switching. For 3 regimes:
            - 0.1: Low switching (stay prob = 0.8)
            - 0.3: Moderate switching (stay prob = 0.4)
            - 0.4: High switching (stay prob = 0.2)
            Default is 0.3.
        freeze_transitions : bool, optional
            If True, the transition matrix is fixed and not updated during
            EM optimization. This ensures high switching probabilities are
            maintained. If False, EM can optimize transitions (may revert
            to lower switching). Default is False.
        emphasize : dict[str, float] or None, optional
            Dictionary mapping feature names to weight multipliers.
            Features are first standardized (mean=0, std=1), then
            multiplied by their respective weights. Higher weights increase
            the feature's influence on regime detection. See fit() method
            for more details. Default is None (all features weighted
            equally).

        Returns
        -------
        self : HMMRegimePredictor
            Returns self for method chaining.

        Raises
        ------
        ValueError
            If training data not prepared, all fitting attempts fail, or
            transition_prob is invalid.

        Examples
        --------
        >>> model = HMMRegimePredictor(n_regimes=3)
        >>> model.prepare_data(df).fit_dynamic(transition_prob=0.3)
        >>>
        >>> # High switching for volatile markets
        >>> model.fit_dynamic(transition_prob=0.4)
        >>>
        >>> # Force high switching (freeze transitions)
        >>> model.fit_dynamic(transition_prob=0.4, freeze_transitions=True)

        Notes
        -----
        The transition matrix is initialized as:
        - Diagonal (stay): 1 - (n_regimes - 1) * transition_prob
        - Off-diagonal (switch): transition_prob

        If freeze_transitions=False, the EM algorithm will optimize from
        this initialization but may revert to lower switching probabilities
        if the data suggests it.

        If freeze_transitions=True, the transition matrix remains fixed,
        guaranteeing higher regime switching throughout predictions.
        """
        if self.train_X is None or self.train_dates is None:
            raise ValueError(
                "Training data not prepared. Please run prepare_data() first."
            )

        # Validate transition_prob
        max_transition = 1.0 / (self.n_regimes - 1)
        if not (0 < transition_prob <= max_transition):
            raise ValueError(
                f"transition_prob must be between 0 and {max_transition:.3f} "
                f"for {self.n_regimes} regimes. Got {transition_prob}"
            )

        stay_prob = 1.0 - (self.n_regimes - 1) * transition_prob
        if stay_prob < 0:
            raise ValueError(
                f"transition_prob={transition_prob} results in negative "
                f"stay probability ({stay_prob:.3f})"
            )

        # Scale features using training data only
        # Scale features with custom weights if provided
        self.feature_weights = np.ones(len(self.feature_cols))
        if emphasize:
            for col, weight in emphasize.items():
                if col in self.feature_cols:
                    self.feature_weights[self.feature_cols.index(col)] = weight
                else:
                    self.logger.error(
                        f"Feature '{col}' not found in feature columns."
                    )
        self.scaler = WeightedScaler(
            feature_cols=self.feature_cols,
            feature_weights=self.feature_weights
        )
        self.train_X_scaled = self.scaler.fit_transform(self.train_X)

        self.logger.info(
            f"Fitting dynamic HMM with {self.n_regimes} regimes..."
        )
        self.logger.info(
            f"Transition initialization: switch={transition_prob:.3f}, "
            f"stay={stay_prob:.3f}, freeze={freeze_transitions}"
        )
        self.logger.debug(
            f"Using {random_restarts} random restarts..."
        )

        best_model = None
        best_score = -np.inf

        for restart in range(random_restarts):
            # Control what parameters get updated during EM
            # By default: 'stmc' (startprob, transmat, means, covars)
            # If freezing transitions: 'smc' (exclude transmat)
            params = 'smc' if freeze_transitions else 'stmc'
            # Don't initialize transmat - we'll set it manually
            init_params = 'smc'  # Initialize start, means, covars only

            # Initialize HMM
            model = hmm.GaussianHMM(
                n_components=self.n_regimes,
                covariance_type=self.covariance_type,
                n_iter=n_iter,
                random_state=42 + restart,
                params=params,  # What to update during EM
                init_params=init_params,  # What to initialize (excludes 't')
                verbose=False
            )

            # Create transition matrix with higher off-diagonal probabilities
            trans_matrix = np.full(
                (self.n_regimes, self.n_regimes),
                transition_prob
            )
            # Diagonal elements (staying in same regime)
            np.fill_diagonal(trans_matrix, stay_prob)

            # Set the transition matrix AFTER creating model but BEFORE fitting
            model.transmat_ = trans_matrix

            if restart == 0:
                self.logger.debug(
                    f"Initial transition matrix:\n{trans_matrix.round(3)}"
                )

            try:
                model.fit(self.train_X_scaled)
                score = model.score(self.train_X_scaled)

                if score > best_score:
                    best_score = score
                    best_model = model

            except Exception as e:
                self.logger.warning(f"Restart {restart+1} failed: {e}")
                continue

        if best_model is None:
            raise ValueError("All HMM fitting attempts failed")

        self.hmm_model = best_model
        self.logger.info(f"Best model log-likelihood: {best_score:.2f}")

        # Log final transition probabilities
        final_trans = self.hmm_model.transmat_
        avg_stay = np.diag(final_trans).mean()
        avg_switch = (final_trans.sum() - np.diag(final_trans).sum()) / \
            (self.n_regimes * (self.n_regimes - 1))
        self.logger.info(
            f"Final avg probabilities: stay={avg_stay:.3f}, "
            f"switch={avg_switch:.3f}"
        )

        # Decode training regimes to understand characteristics
        train_regimes = self.hmm_model.predict(self.train_X_scaled)

        # Create train regimes DataFrame
        train_regimes_df = pd.DataFrame(
            self.train_X, columns=self.feature_cols, index=self.train_dates
        )
        train_regimes_df['Regime'] = train_regimes
        self.train_regimes = train_regimes_df

        self.analyze_regimes(verbose=False)

        return self

    def analyze_regimes(self, verbose: bool = True):
        """
        Analyze characteristics of discovered regimes in training data.
        """
        if self.train_regimes is None:
            self.logger.error(
                "No training regimes data available for analysis. "
                "Please run fit() first."
            )
            return
        else:
            df = self.train_regimes

        if verbose:
            print("\n" + "="*70)
            print("REGIME CHARACTERISTICS (Training Set)")
            print("="*70)

        self.regime_characteristics = {}

        for regime in range(self.n_regimes):
            regime_data = df[df['Regime'] == regime]
            pct = len(regime_data) / len(df) * 100

            if verbose:
                print(
                    f"\nRegime {regime} ({pct:.1f}% of training data, "
                    f"n={len(regime_data)}):"
                )
                print("-" * 70)

            characteristics = {}
            for col in self.feature_cols:
                mean_val = regime_data[col].mean()
                std_val = regime_data[col].std()
                characteristics[col] = {'mean': mean_val, 'std': std_val}
                if verbose:
                    print(
                        f"  {col:15s}: mean={mean_val:7.3f}, "
                        f"std={std_val:6.3f}"
                    )

            self.regime_characteristics[regime] = characteristics

        if verbose:
            # Transition matrix
            print("\n" + "="*70)
            print("TRANSITION MATRIX (Training Set)")
            print("="*70)
            trans_matrix = self.hmm_model.transmat_
            trans_df = pd.DataFrame(
                trans_matrix,
                index=[f"From R{i}" for i in range(self.n_regimes)],
                columns=[f"To R{i}" for i in range(self.n_regimes)]
            )
            print(trans_df.round(3))

            # Regime persistence
            print("\nRegime Persistence:")
            for i in range(self.n_regimes):
                persist_prob = trans_matrix[i, i]
                avg_duration = 1 / (1 - persist_prob) \
                    if persist_prob < 1 else np.inf
                print(
                    f"  Regime {i}: {persist_prob:.3f} probability → avg "
                    f"{avg_duration:.1f} weeks"
                )

    def predict_next_regime(self, X_history, return_probs=True):
        """
        Predict next week's regime given historical features.
        Uses forward algorithm (no future information).

        Args:
            X_history: Historical features (can be single or multiple
                       observations)
            return_probs: If True, return probability distribution

        Returns:
            predicted_regime (int) or probability distribution (array)
        """
        X_scaled = self.scaler.transform(
            X_history.reshape(-1, len(self.feature_cols))
        )

        # Get current state probabilities using forward algorithm
        # This only uses past information (no Viterbi which uses future)
        log_prob, state_probs = self.hmm_model.score_samples(X_scaled)

        # Current state distribution is the last row
        current_state_probs = state_probs[-1]

        # Predict next state using transition matrix
        next_state_probs = current_state_probs @ self.hmm_model.transmat_

        if return_probs:
            return next_state_probs
        else:
            return np.argmax(next_state_probs)

    def predict(self, warmup_size=52):
        """
        Walk-forward backtest: predict each week using only past information.

        This ensures no look-ahead bias. Uses test_X and test_dates stored
        from prepare_data().

        Parameters
        ----------
        warmup_size : int, optional
            Number of weeks from training data to use as warmup for initial
            predictions. Default is 52 weeks.

        Returns
        -------
        results_df : pd.DataFrame
            DataFrame with predictions and probabilities. Columns include:
            - Predicted_Regime : int
            - Prob_Regime_{i} : float for each regime
        """

        if self.train_X is None or self.test_X is None:
            raise ValueError(
                "Data not prepared. Please run prepare_data() first. "
                "You will also need to fit the model using fit()."
            )

        self.logger.info("Conducting walk-forward predictions")

        predictions = []
        probabilities = []

        warmup = self.train_X[-warmup_size:]

        # Add warmup period to history
        merged_history = np.vstack([warmup, self.test_X])
        for i in range(len(self.test_X)):
            history = merged_history[:len(warmup) + i]

            # Predict next regime
            next_probs = self.predict_next_regime(history, return_probs=True)
            next_regime = np.argmax(next_probs)

            predictions.append(next_regime)
            probabilities.append(next_probs)

            if (i + 1) % 52 == 0:
                self.logger.debug(
                    f"Processed {i+1}/{len(self.test_X)} weeks..."
                )

        # Create results DataFrame
        results_df = pd.DataFrame(
            index=pd.to_datetime(self.test_dates),
            data={
                'Regime_Prediction': predictions,
            }
        )

        # Add probabilities
        prob_array = np.array(probabilities)
        for i in range(self.n_regimes):
            results_df[f'Prob_Regime_{i}'] = prob_array[:, i]

        return results_df

    def get_vol_targets(
        self,
        base_vol_target: float | int = 10,
        regime_multipliers: dict | None = None,
        multiplier_range: list = [0.5, 1.5],
        rank_by: str = 'calc_sharpe',
        rank_by_ascending: bool = False,
        warmup_size: int = 52,
        include_performance: bool = True
    ):
        """
        Generate vol target recommendations based on regime predictions.

        Integrates HMM regime predictions with volatility targeting by
        assigning risk multipliers to each regime. Multipliers can be
        specified manually or auto-generated by ranking regimes based on
        historical performance.

        Parameters
        ----------
        base_vol_target : float or int, optional
            Baseline volatility target in percentage (e.g., 10 for 10%).
            Default is 10.
        regime_multipliers : dict or None, optional
            Manual regime rankings as {regime_id: multiplier}.
            For example, {0: 1.5, 1: 1.0, 2: 0.5} means regime 0 gets
            1.5x the base volatility target. If None, multipliers are
            auto-generated. Default is None.
        multiplier_range : list, optional
            Range [min, max] for auto-generated multipliers. Only used
            when regime_multipliers is None. Default is [0.5, 1.5].
        rank_by : str, optional
            Feature name to rank regimes by for auto-generation, or
            'calc_sharpe' to rank by Sharpe ratio (mean LRET / std
            LRET). Default is 'calc_sharpe'.
        rank_by_ascending : bool, optional
            Whether to rank in ascending order (True) or descending
            (False). Only used when rank_by != 'calc_sharpe'.
            Default is False.
        warmup_size : int, optional
            Number of weeks from training data to use as warmup for
            predictions. Passed to predict() method. Default is 52.

        Returns
        -------
        pd.DataFrame
            DataFrame indexed by test dates with columns:
            - Regime_Prediction : int
                Predicted regime for each week
            - Prob_Regime_{i} : float
                Probability of each regime i
            - Vol_Target_Multiplier : float
                Probability-weighted multiplier for the week
            - Vol_Target : float
                Final volatility target (base_vol_target * multiplier)
            - Signal : str
                Risk signal: 'RISK_OFF', 'NEUTRAL', or 'RISK_ON'

        Notes
        -----
        Auto-ranking logic:
        - If rank_by='calc_sharpe': Ranks regimes by Sharpe ratio
          (mean(LRET)/std(LRET)) from training data
        - Otherwise: Ranks regimes by mean of specified feature

        The regime with best rank gets max multiplier, worst gets min
        multiplier, linearly spaced in between.

        If both regime_multipliers and multiplier_range are provided,
        regime_multipliers takes precedence.

        Examples
        --------
        >>> model = HMMRegimePredictor()
        >>> model.prepare_data(df).fit()
        >>>
        >>> # Auto-rank by Sharpe ratio
        >>> targets = model.get_vol_targets(base_vol_target=10)
        >>>
        >>> # Manual multipliers
        >>> targets = model.get_vol_targets(
        ...     base_vol_target=10,
        ...     regime_multipliers={0: 1.5, 1: 1.0, 2: 0.5}
        ... )
        >>>
        >>> # Rank by VIX (lower VIX = higher multiplier)
        >>> targets = model.get_vol_targets(
        ...     base_vol_target=10,
        ...     rank_by='VIX',
        ...     rank_by_ascending=True
        ... )
        """
        # Check params
        if (regime_multipliers is not None) and (multiplier_range is not None):
            self.logger.warning(
                "Both regime_multipliers and multiplier_range provided. "
                "Using regime_multipliers."
            )

        df = self.predict(warmup_size=warmup_size).copy()

        # Extract probability columns
        prob_cols = [
            col for col in df.columns if col.startswith('Prob_Regime_')
        ]

        # ------------------------ REGIME AUTO RANKING ------------------------
        # Forgive me for I have sinned
        # I commented to the best of my ability

        # Auto-rank regimes if not provided
        if regime_multipliers is None and rank_by == 'calc_sharpe':
            # Analyze sharpe ratios by regime to rank them
            self.logger.info(
                "Auto-ranking regimes based on historical performance (SR)..."
            )

            regime_rankings = {i: 0 for i in range(self.n_regimes)}
            regime_multipliers = regime_rankings.copy()

            # Look at training data to rank regimes
            for i in self.regime_characteristics.keys():
                return_info = self.regime_characteristics[i]['LRET']
                sharpe_ratio = return_info['mean'] / return_info['std']
                regime_rankings[i] = float(round(sharpe_ratio, 4))

            self.logger.info(
                f"Regime Sharpe Ratios (train): {regime_rankings}"
            )

            # Sort regimes by sharpe ratio -> ordered list of (regime, sharpe)
            sorted_regimes = sorted(
                regime_rankings.items(), key=lambda x: x[1], reverse=True
            )

            for (regime, _), multiplier in zip(
                reversed(sorted_regimes),
                np.linspace(
                    multiplier_range[0], multiplier_range[1], self.n_regimes
                )
            ):
                regime_multipliers[regime] = float(round(multiplier, 4))

            self.logger.info(f"Regime multipliers: {regime_multipliers}")

        elif regime_multipliers is None:
            # Rank regime based on target features
            self.logger.info(
                "Auto-ranking regimes based on historical "
                f"performance {rank_by}..."
            )

            regime_rankings = {i: 0 for i in range(self.n_regimes)}
            regime_multipliers = regime_rankings.copy()

            # Look at training data to rank regimes
            for i in self.regime_characteristics.keys():
                regime_rankings[i] = (
                    float(round(
                        self.regime_characteristics[i][rank_by]['mean'], 4
                    ))
                )

            self.logger.info(f"Regime {rank_by} (train): {regime_rankings}")

            # Sort regimes by sharpe ratio -> ordered list of (regime, sharpe)
            sorted_regimes = sorted(
                regime_rankings.items(), key=lambda x: x[1], reverse=True
            )

            for (regime, _), multiplier in zip(
                sorted_regimes
                if rank_by_ascending else reversed(sorted_regimes),
                np.linspace(
                    multiplier_range[0], multiplier_range[1], self.n_regimes
                )
            ):
                regime_multipliers[regime] = float(round(multiplier, 4))

            self.logger.info(f"Regime multipliers: {regime_multipliers}")

        # ------------------------ /REGIME AUTO RANKING -----------------------

        # ------------------------ MULTIPLIER CALCULATION ---------------------

        # Calculate vol target multiplier for each week
        week_multipliers = []
        for idx, row in df.iterrows():
            probs = row[prob_cols].values

            # Expected multiplier = probability-weighted average
            multiplier = sum(
                probs[i] * regime_multipliers[i] for i in range(self.n_regimes)
            )
            week_multipliers.append(multiplier)

        df['Vol_Target_Multiplier'] = week_multipliers
        df['Vol_Target'] = base_vol_target * df['Vol_Target_Multiplier']

        # Add risk-on/risk-off signal based on multiplier
        df['Signal'] = pd.cut(
            df['Vol_Target_Multiplier'],
            bins=[0, 0.8, 1.2, np.inf],
            labels=['RISK_OFF', 'NEUTRAL', 'RISK_ON']
        )

        self.logger.info(
            f"Vol target range: {df['Vol_Target'].min():.2f}% to "
            f"{df['Vol_Target'].max():.2f}%"
        )
        self.logger.info(f"Mean vol target: {df['Vol_Target'].mean():.2f}%")

        self.logger.info(
            "Signal distribution: "
            f"{df['Signal'].value_counts(normalize=True).round(3).to_dict()}"
        )

        return df


# ----------------------------------------------------------------------------
# ============================= FUNCTIONS ====================================
# ----------------------------------------------------------------------------


def plot_with_regime(
    vol_results: pd.DataFrame,
    backtest: utils.CompareStrategies,
    leverage: pd.Series | None = None,
    name: str | None = None,
):
    """
    Plot feature over time with regime shading.

    Parameters
    ----------
    vol_results : pd.DataFrame
        DataFrame with regime predictions and feature to plot.
    backtest : utils.CompareStrategies
        Backtest object for performance comparison.
    leverage : pd.Series or None, optional
        Leverage series to plot. Default is None.
    name : str or None, optional
        Title of the plot. Default is None.
    """

    fig = backtest.cumret_vol(
        leverage=leverage,
        name=name,
    )

    # Get the risk off areas
    risk_off = vol_results[vol_results['Signal'] == 'RISK_OFF'].index
    risk_off_periods = [
        (start, start + dt.timedelta(days=6), 'red') for start in risk_off
    ]
    # Get the risk on areas
    risk_on = vol_results[vol_results['Signal'] == 'RISK_ON'].index
    risk_on_periods = [
        (start, start + dt.timedelta(days=6), 'green') for start in risk_on
    ]

    to_colour = risk_off_periods + risk_on_periods

    for ax in fig.axes[0:2]:
        for start, end, color in to_colour:
            ax.axvspan(start, end, color=color, alpha=0.2)

    plt.show()


def test_performance(
    vol_results: pd.DataFrame,
    include_hist: str | None = None,
):
    """
    Test regime signal performance by analyzing Sharpe ratios per signal type.

    Merges regime predictions with forward-looking SPY Sharpe ratios to
    evaluate whether each signal (RISK_ON, NEUTRAL, RISK_OFF) correctly
    identifies favorable or unfavorable market conditions.

    Parameters
    ----------
    vol_results : pd.DataFrame
        DataFrame from get_vol_targets() containing at minimum:
        - Index: datetime dates
        - 'Signal': str, regime signal ('RISK_ON', 'NEUTRAL', 'RISK_OFF')
    include_hist : str or None, optional
        If provided, generates a histogram comparing the relevant column.

    Returns
    -------
    dict
        Dictionary with keys 'RISK ON', 'NEUTRAL', 'RISK OFF', each
        containing a DataFrame with:
        - All columns from vol_results
        - 'SPY Returns': SPY log returns over next week
        - 'SPY Volatility': SPY realized volatility over next week
        - 'Gross Sharpe': SPY Returns / SPY Volatility (forward Sharpe ratio)

        If include_hist is provided, an additional key 'HIST_FIG' contains
        the matplotlib Figure object with the histogram visualization.

    Notes
    -----
    The function uses forward-shifted Sharpe ratios to evaluate whether
    the regime signal correctly predicted the next week's risk-adjusted
    returns. Higher Sharpe ratios during RISK_ON periods and lower
    Sharpe ratios during RISK_OFF periods indicate good regime detection.

    This is for analysis purposes only and does not create look-ahead
    bias in actual predictions, as the Sharpe ratios are only used for
    post-hoc evaluation.
    """

    spy = utils.SPY[['SPY_LRET_1W', 'SPY_VOL_1W']].copy().shift(-1).dropna()
    spy = spy.rename(columns={
        'SPY_LRET_1W': 'SPY Returns',
        'SPY_VOL_1W': 'SPY Volatility',
    })
    spy['Gross Sharpe'] = spy['SPY Returns'] / spy['SPY Volatility']

    target = vol_results[['Signal', 'Vol_Target']].copy()

    # Augment with returns
    merged = target.merge(
        spy,
        how='left',
        left_index=True,
        right_index=True
    )

    out = {
        'RISK ON': merged.loc[merged['Signal'] == 'RISK_ON'],
        'NEUTRAL': merged.loc[merged['Signal'] == 'NEUTRAL'],
        'RISK OFF': merged.loc[merged['Signal'] == 'RISK_OFF'],
    }

    if include_hist:
        # Create histogram with different colour for desired signal
        signal_colors = {
            'RISK ON': 'green',
            'NEUTRAL': 'blue',
            'RISK OFF': 'red',
        }
        fig, ax = plt.subplots(figsize=(8, 4))
        for signal, data in out.items():
            color = signal_colors.get(signal, 'gray')

            # KDE plot
            data[include_hist].dropna().plot.kde(
                ax=ax,
                color=color,
                linewidth=2,
                label=f'{signal} (mean={data[include_hist].mean():.3f})'
            )

        ax.set_xlabel(f'{include_hist}')
        ax.set_ylabel('Density')
        ax.legend(title='Market Regime')

        out['HIST_FIG'] = fig

    return out


def window_predict(
    model: HMMRegimePredictor,
    features: pd.DataFrame,
    window: int | str = 260,
    refit_quarters: int = 1,
    base_vol_target: float = 10,
    test_sdate: dt.datetime = utils.TEST_WINDOW[0],
    test_edate: dt.datetime = utils.TEST_WINDOW[-1],
    emphasize: dict[str, float] | None = None,
):
    """
    Generate regime predictions using a rolling window approach with periodic
    refitting.

    This function implements a walk-forward analysis by refitting the HMM
    model at regular intervals (specified by refit_quarters) using a fixed
    rolling window of historical data. This approach helps adapt to changing
    market conditions while maintaining a consistent lookback period.

    Parameters
    ----------
    model : HMMRegimePredictor
        HMM model instance to use for predictions. Will be refitted multiple
        times during the process.
    features : pd.DataFrame
        Full feature dataset indexed by dates. Should contain all dates from
        (test_sdate - window_size weeks) to test_edate.
    window : int or str, optional
        Size of rolling window in weeks for training data. Default is 260
        (approximately 5 years of weekly data). Can specify 'rolling' to use
        all available data up to each refit date.
    refit_quarters : int, optional
        Number of quarters between model refits. Default is 1 (refit every
        quarter, i.e., every 12 weeks).
    base_vol_target : float, optional
        Baseline volatility target percentage. Default is 10.
    test_sdate : dt.datetime, optional
        Start date for test period. Default is TEST_WINDOW[0].
    test_edate : dt.datetime, optional
        End date for test period. Default is TEST_WINDOW[-1].
    emphasize : dict[str, float] or None, optional
        Dictionary mapping feature names to weight multipliers for fitting.
        Passed to model.fit(). See fit() method for details. Default is None.

    Returns
    -------
    pd.DataFrame
        Concatenated results from all refit periods, containing columns:
        - Regime_Prediction : int
        - Prob_Regime_{i} : float for each regime
        - Vol_Target_Multiplier : float
        - Vol_Target : float
        - Signal : str ('RISK_OFF', 'NEUTRAL', 'RISK_ON')

    Notes
    -----
    The function creates refit dates spaced by (refit_quarters * 12) weeks
    starting from test_sdate. For each refit date:
    1. Creates a training window of size window_size weeks ending at the
       refit date
    2. Refits the HMM model on this window
    3. Generates predictions until the next refit date

    All prediction periods are concatenated and returned as a single
    DataFrame sorted by date.

    Examples
    --------
    >>> model = HMMRegimePredictor(n_regimes=3)
    >>> features = features_df()
    >>> results = rolling_window_predict(
    ...     model, features, window_size=260, refit_quarters=1
    ... )
    """
    refit_frequency = refit_quarters * 3 * 4
    # Create list of refit dates separated by refit_frequency weeks
    refit_dates = pd.date_range(
        start=test_sdate,
        end=test_edate,
        freq=f'{refit_frequency}W-FRI'
    ).tolist()

    # Store results
    results = []

    for date in refit_dates:

        if window == 'rolling':
            start_window = features.index[0]
        else:
            start_window = date - pd.Timedelta(weeks=window)
        # No need to test further than the next prediction
        end_window = date + pd.Timedelta(weeks=refit_frequency - 1)

        df = features.loc[start_window:end_window]
        start_df, end_df = df.index[0].date(), df.index[-1].date()
        logger.info(
            f"Refitting model: {start_df} to {end_df} "
            f"(test start: {date.date()})"
        )

        # Get targets
        results.append(
            model.prepare_data(
                df=df,
                test_start_date=date,
            )
            .fit(emphasize=emphasize)
            .get_vol_targets(base_vol_target=base_vol_target)
        )

    # Concatenate all results
    all_results = pd.concat(results).sort_index()

    return all_results


# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------


if __name__ == '__main__':

    # -------------------------- EXAMPLE USAGE --------------------------------

    example_df = features_df(
        ['SLOPE_2Y_10Y', 'LRET', 'RealVol', 'GARCH_1W',
         'VOLUME', 'VIX_CHG', 'DIST_MA1m', 'DIST_MA1y']
    )

    # Model
    model = HMMRegimePredictor(
        n_regimes=3, covariance_type='full', logger_level='WARNING'
    )
    """
    # Not rolling
    vol_results = model.prepare_data(example_df).fit().get_vol_targets()
    """
    # Create rolling window predictions
    vol_results = window_predict(
        model,
        example_df,
        refit_quarters=1,
    )
    # """
    comp = backtest_target(
        vol_results
        .loc[utils.TEST_WINDOW[0]:utils.TEST_WINDOW[-1], 'Vol_Target']
    )
    print(comp.performance_table())

    analysis = test_performance(vol_results, include_hist='SPY Returns')
    analysis['HIST_FIG'].show()

    for signal, df in analysis.items():
        if signal != 'HIST_FIG':
            print(f"\n=== {signal} ===")
            print(
                df[['SPY Returns', 'SPY Volatility', 'Gross Sharpe']]
                .describe()
            )

    plot_with_regime(vol_results, backtest=comp)
    plt.show()

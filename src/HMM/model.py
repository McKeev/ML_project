"""
File Name: main.py
Author: Cedric McKeever
Date: 2025-10-20
Description:
    Main file for Hidden Markov Model (HMM) implementation.
"""

# ----------------------------------------------------------------------------
# ============================== IMPORTS =====================================
# ----------------------------------------------------------------------------


# First Party Imports
# Third Party Imports
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from hmmlearn import hmm
from sklearn.metrics import accuracy_score, confusion_matrix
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
    regime_characteristics : dict
        Characteristics of each discovered regime. See _analyze_regimes() for
        details. Structure:
        {regime_id: {feature_name: {'mean': value, 'std': value}, ...}, ...}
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
    """

    def __init__(self, n_regimes: int = 3, covariance_type: str = 'full'):
        """
        Parameters
        ----------
        n_regimes: int
            Number of hidden states (regimes)
        covariance_type: str
            'full', 'diag', 'spherical', or 'tied'
        """
        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.scaler = StandardScaler()
        self.hmm_model = None
        self.feature_cols = None
        self.regime_characteristics = None
        self.train_X = None
        self.train_X_scaled = None
        self.test_X = None
        self.train_dates = None
        self.test_dates = None

    def prepare_data(self, df, test_start_date=utils.TEST_WINDOW[0]):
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

        # Split by date
        train_df = df[df.index < test_start_date].copy()
        test_df = df[df.index >= test_start_date].copy()

        logger.info(
            f"Training set: {train_df.index[0]} to {train_df.index[-1]} "
            f"({len(train_df)} weeks)"
        )

        logger.info(
            f"Test set: {test_df.index[0]} to {test_df.index[-1]} "
            f"({len(test_df)} weeks)"
        )

        train_X = train_df[self.feature_cols].values
        test_X = test_df[self.feature_cols].values
        train_dates = train_df.index
        test_dates = test_df.index

        # Handle NaNs (should be redundant)
        if np.isnan(train_X).any() or np.isnan(test_X).any():
            logger.warning(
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

    def fit(self, n_iter=100, random_restarts=10):
        """
        Fit HMM on training data only.

        Uses train_X and train_dates stored from prepare_data().

        Parameters
        ----------
        n_iter : int, optional
            Max iterations for EM algorithm. Default is 100.
        random_restarts : int, optional
            Number of random initializations (pick best). Default is 10.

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
        # Scale features using training data only
        self.train_X_scaled = self.scaler.fit_transform(self.train_X)

        logger.info(f"Fitting Gaussian HMM with {self.n_regimes} regimes...")
        logger.debug(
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
                logger.warning(f"Restart {restart+1} failed: {e}")
                continue

        if best_model is None:
            raise ValueError("All HMM fitting attempts failed")

        self.hmm_model = best_model
        logger.info(f"Best model log-likelihood: {best_score:.2f}")

        # Decode training regimes to understand characteristics
        train_regimes = self.hmm_model.predict(self.train_X_scaled)

        # Create train regimes DataFrame
        train_regimes_df = pd.DataFrame(
            self.train_X, columns=self.feature_cols, index=self.train_dates
        )
        train_regimes_df['Regime'] = train_regimes
        self.train_regimes = train_regimes_df

        self._analyze_regimes()

        return self

    def _analyze_regimes(self):
        """
        Analyze characteristics of discovered regimes in training data.
        """
        if self.train_regimes is None:
            logger.error(
                "No training regimes data available for analysis. "
                "Please run fit() first."
            )
            return
        else:
            df = self.train_regimes

        print("\n" + "="*70)
        print("REGIME CHARACTERISTICS (Training Set)")
        print("="*70)

        self.regime_characteristics = {}

        for regime in range(self.n_regimes):
            regime_data = df[df['Regime'] == regime]
            pct = len(regime_data) / len(df) * 100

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
                print(f"  {col:15s}: mean={mean_val:7.3f}, std={std_val:6.3f}")

            self.regime_characteristics[regime] = characteristics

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

    def backtest(self):
        """
        Walk-forward backtest: predict each week using only past information.

        This ensures no look-ahead bias. Uses test_X and test_dates stored
        from prepare_data().

        Returns
        -------
        results_df : pd.DataFrame
            DataFrame with predictions and probabilities. Columns include:
            - Actual_Regime : int
            - Predicted_Regime : int
            - Prob_Regime_{i} : float for each regime
            - Predicted_Next_Week : int
            - Target_Next_Week : int
        """

        logger.info("CONDUCTING WALK-FORWARD BACKTEST (No Look-Ahead Bias)")

        predictions = []
        probabilities = []

        # We need some initial history to make predictions
        # Use last N weeks of training data as warm-up
        warmup_size = min(52, len(self.test_X))  # Use up to 1 year of history

        for i in range(len(self.test_X)):
            # For each week, use data up to (but not including) current week
            if i == 0:
                # First prediction: can't use test data, only training history
                # In practice, you'd pass the last few training observations
                # For now, we'll just use the first test observation
                history = self.test_X[0:1]
            else:
                # Use all previous test observations
                history = self.test_X[:i]

            # Predict next regime
            next_probs = self.predict_next_regime(history, return_probs=True)
            next_regime = np.argmax(next_probs)

            predictions.append(next_regime)
            probabilities.append(next_probs)

            if (i + 1) % 52 == 0:
                logger.info(f"Processed {i+1}/{len(self.test_X)} weeks...")

        # Get actual regimes from test set (for evaluation)
        test_X_scaled = self.scaler.transform(self.test_X)
        actual_regimes = self.hmm_model.predict(test_X_scaled)

        # Create results DataFrame
        results_df = pd.DataFrame(
            index=pd.to_datetime(self.test_dates),
            data={
                'Actual_Regime': actual_regimes,
                'Predicted_Regime': predictions,
            }
        )

        # Add probabilities
        prob_array = np.array(probabilities)
        for i in range(self.n_regimes):
            results_df[f'Prob_Regime_{i}'] = prob_array[:, i]

        # Note: We're predicting current regime, but offset by 1 for next week
        # Shift predictions forward by 1 to align with "next week" target
        results_df['Predicted_Next_Week'] = (
            results_df['Predicted_Regime'].shift(1)
        )
        results_df['Target_Next_Week'] = (
            results_df['Actual_Regime'].shift(-1)
        )

        # Evaluate on valid rows
        valid_results = results_df.dropna(
            subset=['Predicted_Next_Week', 'Target_Next_Week']
        )

        if len(valid_results) > 0:
            accuracy = (
                valid_results['Predicted_Next_Week']
                == valid_results['Target_Next_Week']
            ).mean()

            print(f"\nNext-Week Prediction Accuracy: {accuracy:.4f}")
            print(f"(Evaluated on {len(valid_results)} weeks)")

            print(
                "\nConfusion Matrix (Predicted Next Week vs Actual Next Week):"
            )
            cm = confusion_matrix(
                valid_results['Target_Next_Week'].astype(int),
                valid_results['Predicted_Next_Week'].astype(int)
            )
            cm_df = pd.DataFrame(
                cm,
                index=[f"Actual R{i}" for i in range(self.n_regimes)],
                columns=[f"Pred R{i}" for i in range(self.n_regimes)]
            )
            print(cm_df)

            # Regime-specific accuracy
            print("\nPer-Regime Accuracy:")
            for regime in range(self.n_regimes):
                regime_mask = valid_results['Target_Next_Week'] == regime
                if regime_mask.sum() > 0:
                    regime_acc = (
                        valid_results.loc[regime_mask, 'Predicted_Next_Week']
                        == regime
                    ).mean()
                    n_samples = regime_mask.sum()
                    print(
                        f"  Regime {regime}: {regime_acc:.4f} (n={n_samples})"
                    )

        return results_df

    def get_vol_target_multiplier(self, regime_probs, regime_rankings=None):
        """
        UNUSED AS OF NOW....
        Convert regime probabilities to volatility target multiplier.

        Args:
            regime_probs: Array of regime probabilities from
                          predict_next_regime()
            regime_rankings: Dict mapping regime number to attractiveness rank
                            e.g., {0: 1.5, 1: 1.0, 2: 0.5} means regime 0 is
                            best If None, will use regime characteristics to
                            determine

        Returns:
            vol_target_multiplier: Scalar to multiply your base vol target by
        """
        if regime_rankings is None:
            # Infer from regime characteristics
            # Rank by Sharpe-like metric: expected return / expected volatility
            # Lower VIX = lower expected vol, higher LRET = better returns
            rankings = {}

            for regime in range(self.n_regimes):
                chars = self.regime_characteristics[regime]

                # Simple heuristic: prefer low VIX, positive momentum
                vix_score = -chars['VIX']['mean']  # Lower is better
                lret_score = chars['LRET']['mean']  # Higher is better

                # Normalize and combine
                composite_score = vix_score * 0.3 + lret_score * 0.7
                rankings[regime] = composite_score

            # Normalize to multipliers (best regime = 1.5x, worst = 0.5x)
            min_score = min(rankings.values())
            max_score = max(rankings.values())
            regime_rankings = {}
            for regime, score in rankings.items():
                # Map to [0.5, 1.5]
                normalized = (
                    0.5 + (score - min_score) / (max_score - min_score)
                )
                regime_rankings[regime] = normalized

        # Compute expected multiplier using regime probabilities
        multiplier = sum(
            regime_probs[regime] * regime_rankings[regime]
            for regime in range(self.n_regimes)
        )

        return multiplier


# ----------------------------------------------------------------------------
# ============================= FUNCTIONS ====================================
# ----------------------------------------------------------------------------


def integrate_with_vol_target(
    results_df,
    base_vol_target=10,
    regime_rankings=None
):
    """
    Integrate HMM regime predictions with volatility targeting system.

    Args:
        results_df: Output from HMMRegimePredictor.backtest()
        base_vol_target: Your baseline volatility target (e.g., 10% = 0.10)
        regime_rankings: Manual regime rankings {regime_id: multiplier}
                        e.g., {0: 1.5, 1: 1.0, 2: 0.5}

    Returns:
        DataFrame with vol target recommendations
    """
    df = results_df.copy()

    # Extract probability columns
    prob_cols = [col for col in df.columns if col.startswith('Prob_Regime_')]
    n_regimes = len(prob_cols)

    # Auto-rank regimes if not provided
    if regime_rankings is None:
        # Analyze actual returns by regime to rank them
        logger.info("Auto-ranking regimes based on historical performance...")

        # We'd need returns data here - for now use simple ranking
        # In practice: calculate Sharpe ratio for each regime from historical
        regime_rankings = {i: 1.0 for i in range(n_regimes)}
        logger.info("Using neutral rankings (1.0 for all regimes)")
        logger.info(
            "RECOMMENDATION: Analyze returns by regime and set custom rankings"
        )

    # Calculate vol target multiplier for each week
    multipliers = []
    for idx, row in df.iterrows():
        probs = row[prob_cols].values

        # Expected multiplier = probability-weighted average
        multiplier = sum(
            probs[i] * regime_rankings[i] for i in range(n_regimes)
        )
        multipliers.append(multiplier)

    df['Vol_Target_Multiplier'] = multipliers
    df['Vol_Target'] = base_vol_target * df['Vol_Target_Multiplier']

    # Add risk-on/risk-off signal based on multiplier
    df['Signal'] = pd.cut(
        df['Vol_Target_Multiplier'],
        bins=[0, 0.8, 1.2, np.inf],
        labels=['RISK_OFF', 'NEUTRAL', 'RISK_ON']
    )

    logger.info(
        f"Vol target range: {df['Vol_Target'].min():.1%} to "
        f"{df['Vol_Target'].max():.1%}"
    )
    logger.info(f"Mean vol target: {df['Vol_Target'].mean():.1%}")

    print("\nSignal distribution:")
    print(df['Signal'].value_counts(normalize=True).round(3))

    return df


# ----------------------------------------------------------------------------
# =============================== MAIN =======================================
# ----------------------------------------------------------------------------


if __name__ == '__main__':
    # EXAMPLE USAGE

    example_df = features_df()[[
        'VIX', 'MACROBUS', 'HY_SPREAD', 'LRET', 'DIST_MA1y'
    ]]

    # Initialize HMM predictor
    model = HMMRegimePredictor(n_regimes=3, covariance_type='full')

    # Prepare data
    model.prepare_data(example_df)

    # Fit HMM on training data
    model.fit(n_iter=100, random_restarts=5)

    # Walk-forward backtest
    results = model.backtest()

    # TARGET VOLATILITIES

    # Define which regimes you prefer
    # Example: If Regime 0 is low-vol/positive-returns, give it high multiplier
    # After analyzing regime characteristics, you might set:
    custom_rankings = {
        0: 1.5,
        1: 1.0,
        2: 0.5,
    }

    vol_results = integrate_with_vol_target(
        results,
        base_vol_target=10,  # 10% base vol target
        regime_rankings=custom_rankings
    )

    vol_results.to_csv(_DIR_ / 'regimes.csv')

    comp = backtest_target(
        vol_results
        .loc[utils.TEST_WINDOW[0]:utils.TEST_WINDOW[-1], 'Vol_Target']
    )
    print(comp.performance_table())

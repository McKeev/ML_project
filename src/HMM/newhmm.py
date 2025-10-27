import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from hmmlearn import hmm
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

from .main import features_df

class HMMRegimePredictor:
    """
    Hidden Markov Model for regime prediction with strict no-leakage design.
    Uses HMM to discover latent market regimes and predict next week's regime.
    """
    
    def __init__(self, n_regimes=3, covariance_type='full'):
        """
        Args:
            n_regimes: Number of hidden states (regimes)
            covariance_type: 'full', 'diag', 'spherical', or 'tied'
        """
        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.scaler = StandardScaler()
        self.hmm_model = None
        self.feature_cols = None
        self.regime_characteristics = None
        
    def prepare_data(self, df, test_start_date='2020-01-01'):
        """
        Prepare train/test sets maintaining temporal order.
        
        Args:
            df: DataFrame with features (indexed by Date)
            test_start_date: Start date for test set
            
        Returns:
            train_X, test_X, train_dates, test_dates
        """
        df = df.copy()
        
        # Feature columns - all available features
        self.feature_cols = list(df.columns)
        
        # Split by date
        train_df = df[df.index < test_start_date].copy()
        test_df = df[df.index >= test_start_date].copy()
        
        print(f"Training set: {train_df.index[0]} to {train_df.index[-1]} ({len(train_df)} weeks)")
        print(f"Test set: {test_df.index[0]} to {test_df.index[-1]} ({len(test_df)} weeks)")
        
        train_X = train_df[self.feature_cols].values
        test_X = test_df[self.feature_cols].values
        train_dates = train_df.index
        test_dates = test_df.index
        
        # Handle NaNs
        if np.isnan(train_X).any() or np.isnan(test_X).any():
            print("Warning: NaN values detected. Filling with forward fill then 0.")
            train_X = pd.DataFrame(train_X, columns=self.feature_cols).fillna(method='ffill').fillna(0).values
            test_X = pd.DataFrame(test_X, columns=self.feature_cols).fillna(method='ffill').fillna(0).values
        
        return train_X, test_X, train_dates, test_dates
    
    def fit(self, train_X, train_dates, n_iter=100, random_restarts=10):
        """
        Fit HMM on training data only.
        
        Args:
            train_X: Training features
            train_dates: Training dates (for display)
            n_iter: Max iterations for EM algorithm
            random_restarts: Number of random initializations (pick best)
        """
        # Scale features using training data only
        train_X_scaled = self.scaler.fit_transform(train_X)
        
        print(f"\nFitting Gaussian HMM with {self.n_regimes} regimes...")
        print(f"Using {random_restarts} random restarts to avoid local optima...")
        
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
                model.fit(train_X_scaled)
                score = model.score(train_X_scaled)
                
                if score > best_score:
                    best_score = score
                    best_model = model
                    
            except Exception as e:
                print(f"Restart {restart+1} failed: {e}")
                continue
        
        if best_model is None:
            raise ValueError("All HMM fitting attempts failed")
        
        self.hmm_model = best_model
        print(f"Best model log-likelihood: {best_score:.2f}")
        
        # Decode training regimes to understand characteristics
        train_regimes = self.hmm_model.predict(train_X_scaled)
        self._analyze_regimes(train_X, train_regimes, train_dates)
        
        return self
    
    def _analyze_regimes(self, X, regimes, dates):
        """
        Analyze characteristics of discovered regimes.
        """
        df = pd.DataFrame(X, columns=self.feature_cols, index=dates)
        df['Regime'] = regimes
        
        print("\n" + "="*70)
        print("REGIME CHARACTERISTICS (Training Set)")
        print("="*70)
        
        self.regime_characteristics = {}
        
        for regime in range(self.n_regimes):
            regime_data = df[df['Regime'] == regime]
            pct = len(regime_data) / len(df) * 100
            
            print(f"\nRegime {regime} ({pct:.1f}% of training data, n={len(regime_data)}):")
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
            avg_duration = 1 / (1 - persist_prob) if persist_prob < 1 else np.inf
            print(f"  Regime {i}: {persist_prob:.3f} probability → avg {avg_duration:.1f} weeks")
    
    def predict_next_regime(self, X_history, return_probs=True):
        """
        Predict next week's regime given historical features.
        Uses forward algorithm (no future information).
        
        Args:
            X_history: Historical features (can be single or multiple observations)
            return_probs: If True, return probability distribution
            
        Returns:
            predicted_regime (int) or probability distribution (array)
        """
        X_scaled = self.scaler.transform(X_history.reshape(-1, len(self.feature_cols)))
        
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
    
    def backtest(self, test_X, test_dates):
        """
        Walk-forward backtest: predict each week using only past information.
        This ensures no look-ahead bias.
        
        Args:
            test_X: Test features
            test_dates: Test dates
            
        Returns:
            DataFrame with predictions and probabilities
        """
        print("\n" + "="*70)
        print("WALK-FORWARD BACKTEST (No Look-Ahead Bias)")
        print("="*70)
        
        predictions = []
        probabilities = []
        
        # We need some initial history to make predictions
        # Use last N weeks of training data as warm-up
        warmup_size = min(52, len(test_X))  # Use up to 1 year of history
        
        for i in range(len(test_X)):
            # For each week, use only data up to (but not including) current week
            if i == 0:
                # First prediction: can't use test data, only training history
                # In practice, you'd pass the last few training observations
                # For now, we'll just use the first test observation
                history = test_X[0:1]
            else:
                # Use all previous test observations
                history = test_X[:i]
            
            # Predict next regime
            next_probs = self.predict_next_regime(history, return_probs=True)
            next_regime = np.argmax(next_probs)
            
            predictions.append(next_regime)
            probabilities.append(next_probs)
            
            if (i + 1) % 52 == 0:
                print(f"Processed {i+1}/{len(test_X)} weeks...")
        
        # Get actual regimes from test set (for evaluation)
        test_X_scaled = self.scaler.transform(test_X)
        actual_regimes = self.hmm_model.predict(test_X_scaled)
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'Date': test_dates,
            'Actual_Regime': actual_regimes,
            'Predicted_Regime': predictions,
        })
        
        # Add probabilities
        prob_array = np.array(probabilities)
        for i in range(self.n_regimes):
            results_df[f'Prob_Regime_{i}'] = prob_array[:, i]
        
        # Note: We're predicting current regime, but offset by 1 for next week
        # Shift predictions forward by 1 to align with "next week" target
        results_df['Predicted_Next_Week'] = results_df['Predicted_Regime'].shift(1)
        results_df['Target_Next_Week'] = results_df['Actual_Regime'].shift(-1)
        
        # Evaluate on valid rows
        valid_results = results_df.dropna(subset=['Predicted_Next_Week', 'Target_Next_Week'])
        
        if len(valid_results) > 0:
            accuracy = (valid_results['Predicted_Next_Week'] == valid_results['Target_Next_Week']).mean()
            print(f"\nNext-Week Prediction Accuracy: {accuracy:.4f}")
            print(f"(Evaluated on {len(valid_results)} weeks)")
            
            print("\nConfusion Matrix (Predicted Next Week vs Actual Next Week):")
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
                        valid_results.loc[regime_mask, 'Predicted_Next_Week'] == regime
                    ).mean()
                    n_samples = regime_mask.sum()
                    print(f"  Regime {regime}: {regime_acc:.4f} (n={n_samples})")
        
        return results_df


# ============================================================================
# EXAMPLE USAGE
# ============================================================================


# example_df = features_df()[['VIX', 'SLOPE_2Y_10Y', 'MACROBUS', 'LRET', 'DIST_MA1y']]
example_df = features_df()


# Initialize HMM predictor
predictor = HMMRegimePredictor(n_regimes=3, covariance_type='full')

# Prepare data
train_X, test_X, train_dates, test_dates = predictor.prepare_data(
    example_df,
    test_start_date='2020-01-01'
)

# Fit HMM on training data
predictor.fit(train_X, train_dates, n_iter=100, random_restarts=5)

# Walk-forward backtest
results = predictor.backtest(test_X, test_dates)

# Display sample predictions
print("\nSample Predictions (first 10 test weeks):")
print(results[['Date', 'Actual_Regime', 'Predicted_Next_Week', 'Target_Next_Week']].head(10))

results.to_csv('hmm_regime_predictions.csv', index=True)

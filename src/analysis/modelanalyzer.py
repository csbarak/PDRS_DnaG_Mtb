"""
ML Model Analysis
Analyzes feature importance, prediction errors, and model performance.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


class ModelAnalyzer:
    """
    Comprehensive analysis of ML model performance.
    
    Analyzes feature importance, prediction errors, and provides
    insights into model behavior and failure modes.
    """
    
    def __init__(self, model, X_train, X_test, y_train, y_test, 
                 feature_names, cluster_labels_test=None):
        """
        Initialize model analyzer.
        
        Parameters:
        -----------
        model : trained model
            XGBoost or other sklearn-compatible model
        X_train, X_test : array-like
            Training and test features
        y_train, y_test : array-like
            Training and test targets
        feature_names : list
            Names of features
        cluster_labels_test : array, optional
            Cluster labels for test set (for cluster-aware analysis)
        """
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = feature_names
        self.cluster_labels_test = cluster_labels_test
        
        # Calculate predictions
        self.y_pred_train = model.predict(X_train)
        self.y_pred_test = model.predict(X_test)
        
        # Calculate metrics
        self.train_metrics = self._calculate_metrics(y_train, self.y_pred_train)
        self.test_metrics = self._calculate_metrics(y_test, self.y_pred_test)
    
    def _calculate_metrics(self, y_true, y_pred):
        """Calculate regression metrics."""
        return {
            'r2': r2_score(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
        }
    
    def print_summary(self):
        """Print model performance summary."""
        print("="*70)
        print("MODEL PERFORMANCE SUMMARY")
        print("="*70)
        
        print("\nTraining Set:")
        for metric, value in self.train_metrics.items():
            print(f"  {metric.upper():6s}: {value:.4f}")
        
        print("\nTest Set:")
        for metric, value in self.test_metrics.items():
            print(f"  {metric.upper():6s}: {value:.4f}")
        
        print(f"\nOverfitting Check:")
        r2_diff = self.train_metrics['r2'] - self.test_metrics['r2']
        print(f"  R² difference: {r2_diff:.4f}")
        
        if r2_diff < 0.05:
            print("  ✓ Good generalization")
        elif r2_diff < 0.10:
            print("  ⚠️ Slight overfitting")
        else:
            print("  ❌ Significant overfitting")
    
    def analyze_feature_importance_native(self, top_n=20, verbose=True):
        """
        Analyze feature importance using model's native method.
        Works for XGBoost, RandomForest, etc.
        """
        if verbose:
            print("\n" + "="*70)
            print("FEATURE IMPORTANCE (Native)")
            print("="*70)
        
        # Get feature importance
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importance = np.abs(self.model.coef_)
        else:
            raise ValueError("Model doesn't have feature_importances_ or coef_")
        
        # Build dataframe
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        if verbose:
            print(f"\nTop {top_n} Most Important Features:")
            print(importance_df.head(top_n).to_string(index=False))
        
        return importance_df
    
    def plot_feature_importance(self, top_n=20, output_path=None, save=True):
        """
        Plot feature importance bar chart.
        """
        importance_df = self.analyze_feature_importance_native(top_n=top_n, verbose=False)
        top_features = importance_df.head(top_n)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(top_features)))
        
        ax.barh(range(len(top_features)), top_features['importance'],
               color=colors, alpha=0.8, edgecolor='black')
        
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'], fontsize=10, fontweight='bold')
        ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Feature Importance', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'feature_importance.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def analyze_feature_importance_shap(self, max_display=20, output_path=None, save=True):
        """
        Analyze feature importance using SHAP values.
        More accurate than native importance.
        """
        try:
            import shap
        except ImportError:
            print("⚠️ SHAP not installed. Install with: pip install shap")
            return None
        
        print("\n" + "="*70)
        print("FEATURE IMPORTANCE (SHAP)")
        print("="*70)
        print("Calculating SHAP values (this may take a minute)...")
        
        # Create explainer
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(self.X_test)
        
        # Summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, self.X_test, 
                         feature_names=self.feature_names,
                         max_display=max_display,
                         show=False)
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'shap_summary.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        # Feature importance plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, self.X_test,
                         feature_names=self.feature_names,
                         plot_type='bar',
                         max_display=max_display,
                         show=False)
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'shap_importance_bar.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        print("✓ SHAP analysis complete")
        
        return shap_values
    
    def analyze_prediction_errors(self, top_n=100, verbose=True):
        """
        Analyze prediction errors to understand model failures.
        """
        if verbose:
            print("\n" + "="*70)
            print("PREDICTION ERROR ANALYSIS")
            print("="*70)
        
        errors = np.abs(self.y_test - self.y_pred_test)
        
        # Summary statistics
        if verbose:
            print(f"\nError Statistics:")
            print(f"  Mean Absolute Error:  {errors.mean():.4f}")
            print(f"  Median Absolute Error: {np.median(errors):.4f}")
            print(f"  Std of Errors:        {errors.std():.4f}")
            print(f"  Max Error:            {errors.max():.4f}")
            print(f"  95th Percentile:      {np.percentile(errors, 95):.4f}")
        
        # Worst predictions
        worst_indices = np.argsort(errors)[-top_n:]
        
        error_analysis = pd.DataFrame({
            'index': worst_indices,
            'true_score': self.y_test[worst_indices],
            'pred_score': self.y_pred_test[worst_indices],
            'error': errors[worst_indices],
        }).sort_values('error', ascending=False)
        
        if verbose:
            print(f"\nWorst {min(10, top_n)} Predictions:")
            print(error_analysis.head(10).to_string(index=False))
        
        # By cluster if available
        if self.cluster_labels_test is not None:
            if verbose:
                print(f"\nError by Cluster:")
            
            cluster_errors = []
            for cluster_id in np.unique(self.cluster_labels_test):
                mask = self.cluster_labels_test == cluster_id
                cluster_err = errors[mask]
                
                cluster_errors.append({
                    'cluster': cluster_id,
                    'n_samples': mask.sum(),
                    'mean_error': cluster_err.mean(),
                    'median_error': np.median(cluster_err),
                    'std_error': cluster_err.std(),
                })
            
            cluster_error_df = pd.DataFrame(cluster_errors).sort_values('mean_error', ascending=False)
            
            if verbose:
                print(cluster_error_df.to_string(index=False))
        
        return error_analysis
    
    def plot_prediction_scatter(self, output_path=None, save=True):
        """
        Scatter plot: predicted vs actual scores.
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # Training set
        ax1 = axes[0]
        ax1.scatter(self.y_train, self.y_pred_train, alpha=0.5, s=20, 
                   edgecolors='black', linewidth=0.5, c='#4ECDC4')
        ax1.plot([self.y_train.min(), self.y_train.max()],
                [self.y_train.min(), self.y_train.max()],
                'r--', linewidth=2, label='Perfect prediction')
        ax1.set_xlabel('True Score', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Predicted Score', fontsize=12, fontweight='bold')
        ax1.set_title(f'Training Set\nR²={self.train_metrics["r2"]:.3f}, RMSE={self.train_metrics["rmse"]:.3f}',
                     fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Test set
        ax2 = axes[1]
        
        if self.cluster_labels_test is not None:
            # Color by cluster
            n_clusters = len(np.unique(self.cluster_labels_test))
            colors = plt.cm.Set3(np.linspace(0, 1, n_clusters))
            
            for cluster_id in np.unique(self.cluster_labels_test):
                mask = self.cluster_labels_test == cluster_id
                ax2.scatter(self.y_test[mask], self.y_pred_test[mask],
                           alpha=0.6, s=20, edgecolors='black', linewidth=0.5,
                           c=[colors[cluster_id]], label=f'Cluster {cluster_id}')
        else:
            ax2.scatter(self.y_test, self.y_pred_test, alpha=0.5, s=20,
                       edgecolors='black', linewidth=0.5, c='#FF6B6B')
        
        ax2.plot([self.y_test.min(), self.y_test.max()],
                [self.y_test.min(), self.y_test.max()],
                'r--', linewidth=2, label='Perfect prediction')
        ax2.set_xlabel('True Score', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Predicted Score', fontsize=12, fontweight='bold')
        ax2.set_title(f'Test Set\nR²={self.test_metrics["r2"]:.3f}, RMSE={self.test_metrics["rmse"]:.3f}',
                     fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        if self.cluster_labels_test is not None:
            ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
        else:
            ax2.legend()
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'prediction_scatter.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def plot_residuals(self, output_path=None, save=True):
        """
        Plot residuals to check for systematic errors.
        """
        residuals_test = self.y_test - self.y_pred_test
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Residuals vs predicted
        ax1 = axes[0]
        ax1.scatter(self.y_pred_test, residuals_test, alpha=0.5, s=20,
                   edgecolors='black', linewidth=0.5, c='#4ECDC4')
        ax1.axhline(0, color='red', linestyle='--', linewidth=2)
        ax1.set_xlabel('Predicted Score', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Residual (True - Predicted)', fontsize=12, fontweight='bold')
        ax1.set_title('Residual Plot', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Residual histogram
        ax2 = axes[1]
        ax2.hist(residuals_test, bins=50, alpha=0.7, color='#4ECDC4',
                edgecolor='black')
        ax2.axvline(0, color='red', linestyle='--', linewidth=2)
        ax2.set_xlabel('Residual', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax2.set_title('Residual Distribution', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save and output_path:
            path = os.path.join(output_path, 'residuals.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {path}")
        
        return fig
    
    def run_full_analysis(self, output_path=None, save=True, 
                         use_shap=True, verbose=True):
        """
        Run complete model analysis pipeline.
        
        Steps:
        1. Print performance summary
        2. Feature importance (native + SHAP)
        3. Prediction scatter plots
        4. Residual analysis
        5. Error analysis
        """
        if output_path and save:
            os.makedirs(output_path, exist_ok=True)
        
        if verbose:
            print("\n" + "="*70)
            print("RUNNING COMPLETE MODEL ANALYSIS")
            print("="*70)
        
        # 1. Summary
        self.print_summary()
        
        # 2. Feature importance
        self.plot_feature_importance(top_n=20, output_path=output_path, save=save)
        
        if use_shap:
            try:
                self.analyze_feature_importance_shap(max_display=20, 
                                                    output_path=output_path, save=save)
            except Exception as e:
                print(f"⚠️ SHAP analysis failed: {e}")
        
        # 3. Predictions
        self.plot_prediction_scatter(output_path=output_path, save=save)
        
        # 4. Residuals
        self.plot_residuals(output_path=output_path, save=save)
        
        # 5. Errors
        self.analyze_prediction_errors(top_n=100, verbose=verbose)
        
        if verbose:
            print("\n" + "="*70)
            print("✓ MODEL ANALYSIS COMPLETE")
            print("="*70)
        
        return self
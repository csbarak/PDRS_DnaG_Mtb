from sklearn.feature_selection import VarianceThreshold, RFE, SelectKBest, RFECV
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns

class FeatureSelector:
    """Class for feature selection and dimensionality reduction."""
    
    def __init__(self, verbose=True):
        """Initialize the feature selector."""
        self.verbose = verbose
        self.selected_features = None
    
    def remove_collinear_features(self, df, threshold=0.9):
        """
        Remove highly correlated features.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing the features
        threshold : float, default=0.9
            Correlation threshold above which features are considered collinear
        
        Returns:
        --------
        pandas.DataFrame
            DataFrame with collinear features removed
        """
        # Calculate correlation matrix
        corr_matrix = df.corr().abs()
        
        # Extract upper triangle
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        # Find features with correlation greater than threshold
        to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
        
        if self.verbose:
            print(f"Removed {len(to_drop)} collinear features with threshold {threshold}")
            print(f"Remaining features: {df.shape[1] - len(to_drop)}")
        
        # Drop highly correlated features
        return df.drop(columns=to_drop)
    
    def select_by_variance(self, df, threshold=0.01):
        """
        Remove features with low variance.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing the features
        threshold : float, default=0.01
            Variance threshold below which features are removed
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with low-variance features removed
        """
        selector = VarianceThreshold(threshold=threshold)
        selector.fit(df)
        
        # Get selected feature indices
        selected_indices = selector.get_support()
        selected_columns = df.columns[selected_indices]
        
        if self.verbose:
            print(f"Removed {df.shape[1] - len(selected_columns)} low-variance features")
            print(f"Remaining features: {len(selected_columns)}")
        
        return df[selected_columns]
    
    def select_by_correlation(self, df, target, threshold=0.1):
        """
        Select features by correlation with target.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing the features
        target : pandas.Series
            Target variable
        threshold : float, default=0.1
            Absolute correlation threshold for feature selection
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with selected features
        """
        # Calculate correlation with target
        if isinstance(target, np.ndarray):
            target = pd.Series(target, index=df.index)

        correlations = df.corrwith(target)
        
        # Select features with abs correlation > threshold
        selected_features = correlations[abs(correlations) > threshold].index.tolist()
        
        if self.verbose:
            print(f"Selected {len(selected_features)} features with |correlation| > {threshold}")
        
        return df[selected_features]
    
    def select_by_rfe(self, df, target, n_features=20):
        """
        Select features using Recursive Feature Elimination.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing the features
        target : pandas.Series
            Target variable
        n_features : int, default=20
            Number of features to select
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with selected features
        """
        # Create and fit model
        model = LinearRegression()
        rfe = RFE(model, n_features_to_select=n_features)
        rfe.fit(df, target)
        
        # Get selected features
        selected_columns = df.columns[rfe.support_]
        
        if self.verbose:
            print(f"Selected {len(selected_columns)} features using RFE")
        
        return df[selected_columns]
    
    def select_kmer_features_by_group_difference(self, df, binding_threshold, k_range=(1, 5), top_n=15):
        """
        Select k-mer features with the biggest difference between binding groups.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing features and sequence data
        binding_threshold : float, default=0.3
            Threshold for separating high/low binding groups
        k_range : tuple, default=(1, 5)
            Range of k values for k-mers (min, max+1)
        top_n : int, default=15
            Number of top features to select for each k
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with selected k-mer features
        list
            List of selected feature names
        """
        selected_features = []
        # Create binding groups
        df_with_binding = df.copy()
        df_with_binding['Binding'] = np.where(df_with_binding['score'] < binding_threshold, 0, 1)
        counter_columns = df_with_binding.filter(regex='_Count').columns
        # Process each k in range
        for k in range(k_range[0], k_range[1]):
            # Get k-mer count features where motif length equals k
            kmer_features = [col for col in counter_columns if len(col.split('_')[0]) == k]
            
            if not kmer_features:
                continue                
            # Group by binding and calculate mean for each feature
            grouped_data = df_with_binding.groupby('Binding')
            binding_summaries = grouped_data[kmer_features].mean()
            
            # Calculate absolute difference between high and low binding groups
            diff = (binding_summaries.loc[1] - binding_summaries.loc[0]).abs()
            
            # Select top N features with biggest difference
            top_features = diff.nlargest(top_n).index.tolist()
            selected_features.extend(top_features)
            
            if self.verbose:
                print(f"Selected {len(top_features)} features for k={k}")
        
        self.selected_features = selected_features
        
        if self.verbose:
            print(f"Total selected features: {len(selected_features)}")
            
        return df[selected_features], selected_features

    def select_significant_features(self, df, target, threshold=0.3, alpha=0.05):
        """
        Select features with statistically significant difference between groups.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            DataFrame containing the features
        target : pandas.Series
            Target variable
        threshold : float, default=0.3
            Threshold to separate high/low groups
        alpha : float, default=0.05
            Significance level for selection
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with selected features
        """
        significant_features = []
        
        # Create high/low groups
        high_group_mask = target > threshold
        
        for col in df.columns:
            # Skip non-numeric features
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
                
            # Get values for high/low groups
            high_values = df.loc[high_group_mask, col]
            low_values = df.loc[~high_group_mask, col]
            
            # Perform Mann-Whitney U test
            _, p_value = mannwhitneyu(high_values, low_values, alternative='two-sided')
            
            # If statistically significant, add to list
            if p_value < alpha:
                significant_features.append(col)
        
        if self.verbose:
            print(f"Selected {len(significant_features)} statistically significant features")
            
        return df[significant_features], significant_features

    def correlation_data(self, df):
        # Get all feature columns ending with "_Count"
        features = df.filter(regex="_Count").columns
        thresholds = [0.05,0.1,0.15,0.20,0.25,0.30,0.35,0.4]

        # Compute correlation for each feature with 'score'
        correlation_results = {}
        for feature in features:
            correlation_results[feature] = df[[feature, 'score']].corr().iloc[0, 1]  # Extract correlation value

        # Convert dictionary to a DataFrame
        correlation_df = pd.DataFrame.from_dict(correlation_results, orient='index', columns=['Correlation'])

        # Sort by absolute correlation value for better analysis
        correlation_df = correlation_df.sort_values(by='Correlation', ascending=False)

        features_for_high_group = correlation_df[correlation_df['Correlation'] > 0].index
        features_for_low_group = correlation_df[correlation_df['Correlation'] < 0].index

        statistical_test_df_for_high = pd.DataFrame()
        statistical_test_df_for_low = pd.DataFrame()

        for threshold in thresholds:
            for feature in features_for_high_group:
                high_score_group = df[df['score'] >= threshold][feature]
                all_data_group = df[feature]

                # Step 2: Compute means and standard deviations
                mean_high = high_score_group.mean()
                mean_all = all_data_group.mean()
                std_high = high_score_group.std()
                std_all = all_data_group.std()

                # Step 3: Perform Mann-Whitney U test
                u_stat, p_value = mannwhitneyu(high_score_group, all_data_group, alternative='greater')

                # Step 4: Print results
                if p_value < 0.05:
                    significance = "✅"
                else:
                    significance = "❌"

                new_row = pd.DataFrame({
                'Feature': [feature],
                'mean_high': [mean_high],
                'mean_all': [mean_all],
                'std_high': [std_high],
                'std_all': [std_all],
                'U-Statistic': [u_stat],
                'P-Value': [p_value],
                'Significance': [significance],
                'threshold': [threshold]
                })
                statistical_test_df_for_high = pd.concat([statistical_test_df_for_high, new_row], ignore_index=True)

        for threshold in thresholds:
            for feature in features_for_low_group:
                low_score_group = df[df['score'] <= threshold][feature]
                all_data_group = df[feature]

                # Step 2: Compute means and standard deviations
                mean_low = low_score_group.mean()
                mean_all = all_data_group.mean()
                std_low = low_score_group.std()
                std_all = all_data_group.std()
                # Step 3: Perform Mann-Whitney U test
                u_stat, p_value = mannwhitneyu(low_score_group,all_data_group, alternative='greater')

                # Step 4: Print results
                if p_value < 0.05:
                    significance = "✅"
                else:
                    significance = "❌"

                new_row = pd.DataFrame({
                'Feature': [feature],
                'mean_low': [mean_low],
                'mean_all': [mean_all],
                'std_low': [std_low],
                'std_all': [std_all],
                'U-Statistic': [u_stat],
                'P-Value': [p_value],
                'Significance': [significance],
                'threshold': [threshold]
                })
                statistical_test_df_for_low = pd.concat([statistical_test_df_for_low, new_row], ignore_index=True)

        return statistical_test_df_for_high, statistical_test_df_for_low
                
    def forward_feature_selection(self, X, y, n_features_to_select=None, model_type='regressor', cv=5):
        """
        Perform forward feature selection to identify the best features.
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Feature matrix
        y : pandas.Series
            Target variable
        n_features_to_select : int, optional
            Number of features to select. If None, will select based on automatic criteria.
            If 'auto', will use tolerance to select optimal number of features.
        model_type : str, default='regressor'
            Type of model to use ('regressor' or 'classifier')
        cv : int, default=5
            Number of cross-validation folds
            
        Returns:
        --------
        list
            List of selected feature names
        """
        # Make sure target variable isn't in the features
        target_col_names = ["F488 Median (Median)", 'target', 'score', 'y', 'label', 'Target', 'Score', 'Label']
        X = X.drop(columns=[col for col in target_col_names if col in X.columns], errors='ignore')
            
        # Set a default n_features if not provided
        if n_features_to_select is None or n_features_to_select == 'auto':
            # Use an adaptive approach instead of a fixed number
            n_features_to_select = min(30, max(5, X.shape[1] // 3))
            
        if self.verbose:
            print(f"Starting forward feature selection to select {n_features_to_select} features")
        
        # Check if target is continuous or discrete
        is_continuous = len(np.unique(y)) > 10  # Heuristic: if more than 10 unique values, likely regression
        effective_model_type = 'regressor' if is_continuous else model_type
        
        if self.verbose:
            if model_type != effective_model_type:
                print(f"Warning: Target appears continuous but model_type was '{model_type}'. Using 'regressor' instead.")
                
        # Choose model based on effective type
        if effective_model_type == 'regressor':
            model = RandomForestRegressor(random_state=42)
            scoring = 'r2'
        else:
            model = RandomForestClassifier(random_state=42)
            scoring = 'accuracy'
        
        # Initialize the sequential feature selector with simplified parameters
        sfs_forward = SequentialFeatureSelector(
            model, 
            n_features_to_select=n_features_to_select if not isinstance(n_features_to_select, str) else 'auto',
            direction='forward',
            cv=2,  # Always use 2 CV folds as requested
            n_jobs=-1,      # Use all available CPU cores
            scoring=scoring,
            tol=5e-2        # Higher tolerance for faster convergence as requested
        )
        
        if self.verbose:
            print(f"Starting forward feature selection, this may take some time...")
            import time
            start_time = time.time()
            
        # Fit the selector
        try:
            sfs_forward.fit(X, y)

            if self.verbose:
                end_time = time.time()
                print(f"Forward selection fit completed in {end_time - start_time:.2f} seconds")
                
            # Get the selected features
            selected_features = X.columns[sfs_forward.get_support()].tolist()
        except Exception as e:
            print(f"Error during forward feature selection: {e}")
            print("Using a faster alternative method...")
            
            # Fallback to a simpler and faster approach
            # Calculate feature importance using the model directly
            model.fit(X, y)
            importances = model.feature_importances_
            
            # Select top n_features_to_select features
            indices = np.argsort(importances)[::-1][:n_features_to_select]
            selected_features = X.columns[indices].tolist()
        
        if self.verbose:
            print(f"Forward selection complete. Selected {len(selected_features)} features.")
            print(f"Selected features: {selected_features}")
            
        return selected_features

    def backward_feature_selection(self, X, y, n_features_to_select=None, model_type='regressor', cv=5):
        """
        Perform backward feature selection to identify the best features.
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Feature matrix
        y : pandas.Series
            Target variable
        n_features_to_select : int, optional
            Number of features to select. If None, will select based on automatic criteria.
            If 'auto', will use tolerance to select optimal number of features.
        model_type : str, default='regressor'
            Type of model to use ('regressor' or 'classifier')
        cv : int, default=5
            Number of cross-validation folds
            
        Returns:
        --------
        list
            List of selected feature names
        """
        # Make sure target variable isn't in the features
        target_col_names = ["F488 Median (Median)", 'target', 'score', 'y', 'label', 'Target', 'Score', 'Label']
        X = X.drop(columns=[col for col in target_col_names if col in X.columns], errors='ignore')
            
        # Set a default n_features if not provided
        if n_features_to_select is None or n_features_to_select == 'auto':
            # Use an adaptive approach instead of a fixed number
            n_features_to_select = min(30, max(5, X.shape[1] // 3))
            
        if self.verbose:
            print(f"Starting backward feature selection to select {n_features_to_select} features from {X.shape[1]} features")
        
        # Skip pre-filtering for simplicity as requested
        if self.verbose and X.shape[1] > 100:
            print(f"Feature count is large ({X.shape[1]}). This might take some time, but we're using simplified parameters for faster execution.")
        
        # Check if target is continuous or discrete
        is_continuous = len(np.unique(y)) > 10  # Heuristic: if more than 10 unique values, likely regression
        effective_model_type = 'regressor' if is_continuous else model_type
        
        if self.verbose:
            if model_type != effective_model_type:
                print(f"Warning: Target appears continuous but model_type was '{model_type}'. Using 'regressor' instead.")
                
        # Choose model based on effective type
        if effective_model_type == 'regressor':
            model = RandomForestRegressor(n_estimators=50, random_state=42)  # Reduced n_estimators for speed
            scoring = 'r2'
        else:
            model = RandomForestClassifier(n_estimators=50, random_state=42)  # Reduced n_estimators for speed
            scoring = 'accuracy'
            
        # Check if feature count is still too large (more than 50) even after pre-filtering
        # If so, skip SequentialFeatureSelector and use a faster approach
        if X.shape[1] > 50:
            if self.verbose:
                print(f"Feature count ({X.shape[1]}) is still too large for efficient backward selection.")
                print(f"Using direct importance-based selection instead.")
                
            # Calculate feature importance and select top features
            model.fit(X, y)
            importances = model.feature_importances_
            
            # Select top n_features_to_select features
            indices = np.argsort(importances)[::-1][:n_features_to_select]
            selected_features = X.columns[indices].tolist()
            
            if self.verbose:
                print(f"Fast importance-based selection completed")
                print(f"Selected {len(selected_features)} features.")
                
            return selected_features
        
        # Initialize the sequential feature selector with simplified parameters
        sfs_backward = SequentialFeatureSelector(
            model, 
            n_features_to_select=n_features_to_select if not isinstance(n_features_to_select, str) else 'auto',
            direction='backward',
            cv=2,  # Always use 2 CV folds as requested
            n_jobs=-1,      # Use all available CPU cores
            scoring=scoring,
            tol=5e-2        # Higher tolerance for faster convergence as requested
        )
        
        if self.verbose:
            print(f"Starting backward feature selection with SFS, this may take some time...")
        
        # Fit the selector - simplified version without threading/timing complexity
        try:
            if self.verbose:
                print("Fitting backward feature selector...")
                
            # Simple direct fit without threading or timeouts
            sfs_backward.fit(X, y)
            selected_features = X.columns[sfs_backward.get_support()].tolist()
            
        except Exception as e:
            # If selection fails, fall back to importance-based selection
            print(f"Error during backward feature selection: {e}")
            print("Using importance-based selection as fallback...")
            
            # Use importance-based selection
            model.fit(X, y)
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:n_features_to_select]
            selected_features = X.columns[indices].tolist()
        
        if self.verbose:
            print(f"Backward selection complete. Selected {len(selected_features)} features.")
            
        return selected_features
        
    def combined_feature_selection(self, X, y, n_features_forward=None, n_features_backward=None, model_type='regressor', scoring=None, cv=5):
        """
        Performs both forward and backward feature selection and combines the results
        
        Parameters:
        -----------
        X : pandas DataFrame
            The feature matrix
        y : pandas Series
            The target variable
        n_features_forward : int or 'auto', optional
            Number of features to select using forward selection.
            If 'auto', will use automatic criteria.
        n_features_backward : int or 'auto', optional
            Number of features to select using backward selection.
            If 'auto', will use automatic criteria.
        model_type : str, optional
            Type of model to use for feature selection ('classifier' or 'regressor')
        scoring : str, optional
            Scoring metric to use
        cv : int, optional
            Number of cross-validation folds
        
        Returns:
        --------
        tuple
            (union_features, forward_features, backward_features) - Lists of selected feature names
        """
        # Skip timing for simplicity
        
        # Make sure target variable isn't in the features
        target_col_names = ['target', 'score', 'y', 'label', 'Target', 'Score', 'Label']
        X = X.drop(columns=[col for col in target_col_names if col in X.columns], errors='ignore')
        
        # Check if we should limit feature count based on dataset size
        max_features = min(X.shape[1], 30)  # Limit to 30 features maximum by default
        
        # Use default n_features if not specified, with reasonable limits
        if n_features_forward is None or n_features_forward == 'auto':
            n_features_forward = min(max_features // 2, X.shape[1] // 3)
            
        if n_features_backward is None or n_features_backward == 'auto':
            n_features_backward = min(max_features // 2, X.shape[1] // 3)
        
        # Check if target is continuous or discrete
        is_continuous = len(np.unique(y)) > 10  # Heuristic: if more than 10 unique values, likely regression
        effective_model_type = 'regressor' if is_continuous else model_type
        
        if self.verbose:
            print(f"Starting combined feature selection process...")
            print(f"Dataset has {X.shape[1]} total features")
            print(f"Target has {len(np.unique(y))} unique values")
            print(f"Using {effective_model_type} for feature selection")
            print(f"Will select up to {n_features_forward} features with forward selection")
            print(f"Will select up to {n_features_backward} features with backward selection")
        
        # Perform forward feature selection with simplified parameters
        try:
            forward_features = self.forward_feature_selection(X, y, n_features_forward, effective_model_type, cv=2)
            if self.verbose:
                print(f"Forward selection completed")
        except Exception as e:
            print(f"Error in forward selection: {e}")
            forward_features = []
        
        # Perform backward feature selection if dataset is not too large
        max_features_for_backward = self.config.get("max_features_for_backward", 100) if hasattr(self, "config") else 100
        
        if X.shape[1] > max_features_for_backward and self.verbose:
            print(f"Dataset has {X.shape[1]} features, which may be too many for efficient backward selection.")
            print(f"Consider using 'fast' selection method instead for large feature sets.")
        
        try:
            # Use simplified backward feature selection with cv=2 and larger tolerance
            backward_features = self.backward_feature_selection(X, y, n_features_backward, effective_model_type, cv=2)
            if self.verbose:
                print(f"Backward selection completed")
        except Exception as e:
            print(f"Error in backward selection: {e}")
            print("Falling back to fast feature selection method...")
            try:
                backward_features = self.fast_feature_selection(X, y, n_features_backward, effective_model_type)
                print(f"Fallback feature selection complete. Selected {len(backward_features)} features.")
            except Exception:
                print("Fallback also failed. Using forward features only.")
                backward_features = []
        
        # Combine the features (union)
        if not forward_features and not backward_features:
            # If both methods failed, fall back to fast feature selection
            print("Both forward and backward selection failed. Using fast feature selection as fallback.")
            union_features = self.fast_feature_selection(X, y, 
                                                       n_features_to_select=min(30, X.shape[1] // 3), 
                                                       model_type=effective_model_type)
            forward_features = union_features.copy()  # For compatibility
            backward_features = union_features.copy()  # For compatibility
        elif not forward_features:
            # If only forward selection failed, use backward features
            union_features = backward_features
        elif not backward_features:
            # If only backward selection failed, use forward features
            union_features = forward_features
        else:
            # If both methods succeeded, take the union
            union_features = list(set(forward_features) | set(backward_features))
        
        if self.verbose:
            print(f"Combined selection complete.")
            print(f"Forward features: {len(forward_features)}")
            if forward_features:
                print(f"  Selected: {', '.join(forward_features[:5])}" + ("..." if len(forward_features) > 5 else ""))
                
            print(f"Backward features: {len(backward_features)}")
            if backward_features:
                print(f"  Selected: {', '.join(backward_features[:5])}" + ("..." if len(backward_features) > 5 else ""))
                
            print(f"Union of features: {len(union_features)}")
            
            # Create a comparison visualization
            try:
                plt.figure(figsize=(10, 6))
                
                # Calculate sets for visualization
                forward_only = set(forward_features) - set(backward_features)
                backward_only = set(backward_features) - set(forward_features)
                both = set(forward_features) & set(backward_features)
                
                # Create a bar chart showing the counts
                counts = [len(forward_only), len(backward_only), len(both)]
                labels = ['Forward Only', 'Backward Only', 'Both Methods']
                colors = ['skyblue', 'lightgreen', 'coral']
                
                plt.bar(labels, counts, color=colors)
                plt.title('Feature Selection Methods Comparison')
                plt.xlabel('Selection Method')
                plt.ylabel('Number of Features')
                
                # Add the feature counts as text on the bars
                for i, count in enumerate(counts):
                    plt.text(i, count + 0.1, str(count), ha='center')
                    
                plt.tight_layout()
                import os
                base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
                feat_dir = os.path.join(base, 'features')
                os.makedirs(feat_dir, exist_ok=True)
                out_path = os.path.join(feat_dir, 'feature_selection_comparison.png')
                plt.savefig(out_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f"Visualization saved to '{out_path}'")
            except Exception as e:
                print(f"Error creating visualization: {e}")
        
        return union_features, forward_features, backward_features
        
    def fast_feature_selection(self, X, y, n_features_to_select=None, model_type='regressor', scoring='r2'):
        """
        Performs a fast feature selection using feature importance from a Random Forest model.
        This is much faster than sequential feature selection methods.
        
        Parameters:
        -----------
        X : pandas DataFrame
            The feature matrix
        y : pandas Series
            The target variable
        n_features_to_select : int, optional
            Number of features to select. If None, will select features based on importance threshold.
        model_type : str, default='regressor'
            Type of model to use ('regressor' or 'classifier')
        scoring : str, default='r2'
            Scoring metric to use
            
        Returns:
        --------
        list
            List of selected feature names
        """
        import time
        start_time = time.time()
        
        # Make sure target variable isn't in the features
        target_col_names = ['target', 'score', 'y', 'label', 'Target', 'Score', 'Label']
        X = X.drop(columns=[col for col in target_col_names if col in X.columns], errors='ignore')
        
        # Default number of features to select
        if n_features_to_select is None or n_features_to_select == 'auto':
            n_features_to_select = min(30, max(5, X.shape[1] // 3))
        
        # Check if target is continuous or discrete
        is_continuous = len(np.unique(y)) > 10  # Heuristic: if more than 10 unique values, likely regression
        effective_model_type = 'regressor' if is_continuous else model_type
        
        if self.verbose:
            print(f"Starting fast feature selection to select {n_features_to_select} features")
            print(f"Target has {len(np.unique(y))} unique values")
            print(f"Using {effective_model_type} for feature selection")
        
        # Choose model based on effective type
        if effective_model_type == 'regressor':
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            
        # Train model and get feature importances
        model.fit(X, y)
        importances = model.feature_importances_
        
        # Create a DataFrame with features and their importances
        feature_importances = pd.DataFrame({
            'Feature': X.columns,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        # If auto selection mode, use importance threshold
        if isinstance(n_features_to_select, str) and n_features_to_select == 'auto':
            # Use a threshold based on the distribution of importances
            importance_threshold = feature_importances['Importance'].mean() + 0.5 * feature_importances['Importance'].std()
            selected_features = feature_importances[feature_importances['Importance'] > importance_threshold]['Feature'].tolist()
            
            # Ensure we have a reasonable number of features
            if len(selected_features) < 3:
                # Fall back to top 5 if threshold is too strict
                selected_features = feature_importances['Feature'][:5].tolist()
            elif len(selected_features) > X.shape[1] // 2:
                # Limit to half of original features if too many pass the threshold
                selected_features = feature_importances['Feature'][:X.shape[1] // 2].tolist()
        else:
            # Select top n_features_to_select features
            selected_features = feature_importances['Feature'][:n_features_to_select].tolist()
        
        if self.verbose:
            print(f"Fast feature selection complete in {time.time() - start_time:.2f} seconds")
            print(f"Selected {len(selected_features)} features")
            
            # Visualize feature importances
            try:
                plt.figure(figsize=(10, 6))
                
                # Plot top 20 features (or all if less than 20)
                top_n = min(20, len(feature_importances))
                sns.barplot(x='Importance', y='Feature', 
                            data=feature_importances.head(top_n),
                            palette='viridis')
                
                plt.title('Feature Importances (Top 20)')
                plt.tight_layout()
                import os
                base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
                feat_dir = os.path.join(base, 'features')
                os.makedirs(feat_dir, exist_ok=True)
                out_png = os.path.join(feat_dir, 'feature_importances.png')
                out_csv = os.path.join(feat_dir, 'feature_importances.csv')
                plt.savefig(out_png, dpi=300, bbox_inches='tight')
                plt.close()
                
                # Save the full feature importance table
                feature_importances.to_csv(out_csv, index=False)
                
                print(f"Feature importance visualization saved to '{out_png}'")
                print(f"Full feature importance table saved to '{out_csv}'")
            except Exception as e:
                print(f"Error creating visualization: {e}")
            
        return selected_features

    def mutual_information_selection(self, X, y, n_features_to_select=None, model_type='regressor'):
        """
        Selects features based on mutual information scores, which measures dependency between variables.
        Works well with both linear and non-linear relationships.
        
        Parameters:
        -----------
        X : pandas DataFrame
            The feature matrix
        y : pandas Series
            The target variable
        n_features_to_select : int, optional
            Number of features to select. If None, will select based on MI score threshold.
        model_type : str, default='regressor'
            Type of model to use ('regressor' or 'classifier')
            
        Returns:
        --------
        list
            List of selected feature names
        """
        import time
        start_time = time.time()
        
        # Make sure target variable isn't in the features
        target_col_names = ['target', 'score', 'y', 'label', 'Target', 'Score', 'Label']
        X = X.drop(columns=[col for col in target_col_names if col in X.columns], errors='ignore')
        
        # Default number of features to select
        if n_features_to_select is None or n_features_to_select == 'auto':
            n_features_to_select = min(30, max(5, X.shape[1] // 3))
        
        # Check if target is continuous or discrete
        is_continuous = len(np.unique(y)) > 10  # Heuristic: if more than 10 unique values, likely regression
        effective_model_type = 'regressor' if is_continuous else 'classifier'
        
        if self.verbose:
            print(f"Starting mutual information feature selection to select {n_features_to_select} features")
            print(f"Target has {len(np.unique(y))} unique values")
            print(f"Using {effective_model_type} algorithm")
        
        # Use appropriate mutual information function
        if effective_model_type == 'regressor':
            mi_func = mutual_info_regression
        else:
            mi_func = mutual_info_classif
            
        # Calculate mutual information scores
        mi_scores = mi_func(X, y, random_state=42)
        
        # Create a DataFrame with features and their MI scores
        mi_results = pd.DataFrame({
            'Feature': X.columns,
            'MI_Score': mi_scores
        }).sort_values('MI_Score', ascending=False)
        
        # If auto selection mode, use MI score threshold
        if isinstance(n_features_to_select, str) and n_features_to_select == 'auto':
            # Use a threshold based on the distribution of MI scores
            mi_threshold = mi_results['MI_Score'].mean() + 0.5 * mi_results['MI_Score'].std()
            selected_features = mi_results[mi_results['MI_Score'] > mi_threshold]['Feature'].tolist()
            
            # Ensure we have a reasonable number of features
            if len(selected_features) < 3:
                # Fall back to top 5 if threshold is too strict
                selected_features = mi_results['Feature'][:5].tolist()
            elif len(selected_features) > X.shape[1] // 2:
                # Limit to half of original features if too many pass the threshold
                selected_features = mi_results['Feature'][:X.shape[1] // 2].tolist()
        else:
            # Select top n_features_to_select features
            selected_features = mi_results['Feature'][:n_features_to_select].tolist()
        
        if self.verbose:
            print(f"Mutual information selection complete in {time.time() - start_time:.2f} seconds")
            print(f"Selected {len(selected_features)} features based on MI scores")
            
            # Visualize MI scores
            try:
                plt.figure(figsize=(10, 6))
                
                # Plot top 20 features (or all if less than 20)
                top_n = min(20, len(mi_results))
                sns.barplot(x='MI_Score', y='Feature', 
                            data=mi_results.head(top_n),
                            palette='viridis')
                
                plt.title('Mutual Information Scores (Top 20)')
                plt.tight_layout()
                import os
                base = os.environ.get('PRIMASE_RESULTS_BASE', 'results')
                feat_dir = os.path.join(base, 'features')
                os.makedirs(feat_dir, exist_ok=True)
                out_png = os.path.join(feat_dir, 'mutual_information_scores.png')
                out_csv = os.path.join(feat_dir, 'mutual_information_scores.csv')
                plt.savefig(out_png, dpi=300, bbox_inches='tight')
                plt.close()
                
                # Save the full MI score table
                mi_results.to_csv(out_csv, index=False)
                
                print(f"Mutual information visualization saved to '{out_png}'")
                print(f"Full mutual information table saved to '{out_csv}'")
            except Exception as e:
                print(f"Error creating visualization: {e}")
            
        return selected_features
        
        return statistical_test_df_for_high, statistical_test_df_for_low

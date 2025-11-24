"""
Lasso Path Explorer - Interactive Streamlit App
A professional tool for understanding and visualizing Lasso Regression
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import Lasso, LassoCV, Ridge, LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.datasets import fetch_california_housing, load_diabetes
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Lasso Path Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stExpander {
        border: 1px solid #e0e0e0;
        border-radius: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# Cache expensive operations
@st.cache_data
def load_builtin_dataset(dataset_name):
    """Load built-in datasets"""
    if dataset_name == "California Housing":
        data = fetch_california_housing(as_frame=True)
        df = data.frame
        target = 'MedHouseVal'
    elif dataset_name == "Diabetes":
        data = load_diabetes(as_frame=True)
        df = data.frame
        target = 'target'
    else:
        return None, None
    return df, target

@st.cache_data
def compute_lasso_path(X, y, alphas, standardize=True):
    """Compute Lasso path for given alpha values"""
    if standardize:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X
        scaler = None
    
    coefs = []
    for alpha in alphas:
        lasso = Lasso(alpha=alpha, max_iter=2000)
        lasso.fit(X_scaled, y)
        coefs.append(lasso.coef_)
    
    return np.array(coefs), scaler

@st.cache_data
def compute_lassocv(X, y, alphas, cv=5):
    """Compute LassoCV to find optimal alpha and get CV scores"""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Use LassoCV for efficient cross-validation
    lassocv = LassoCV(alphas=alphas, cv=cv, max_iter=2000, random_state=42)
    lassocv.fit(X_scaled, y)
    
    # Get mean test scores (MSE) for each alpha
    # LassoCV stores negative MSE, so we negate it
    # mse_path_ shape: (n_alphas, n_folds)
    cv_scores = -lassocv.mse_path_.mean(axis=1) if hasattr(lassocv, 'mse_path_') else np.array([-lassocv.score(X_scaled, y)])
    
    return lassocv, cv_scores, scaler

def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Lasso Path Explorer</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Interactive visualization and analysis of Lasso Regression</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Controls")
        
        # Dataset selection
        st.subheader("📁 Data Source")
        data_source = st.radio(
            "Choose data source:",
            ["Built-in Dataset", "Upload CSV"],
            help="Select a built-in dataset or upload your own CSV file"
        )
        
        dataset = None
        target_col = None
        feature_cols = None
        min_alpha_exp = -3.0  # Default values
        max_alpha_exp = 1.0
        num_alphas = 100
        
        if data_source == "Built-in Dataset":
            dataset_name = st.selectbox(
                "Select dataset:",
                ["California Housing", "Diabetes"],
                help="California Housing: Predict median house values\nDiabetes: Predict disease progression"
            )
            
            with st.spinner("Loading dataset..."):
                dataset, default_target = load_builtin_dataset(dataset_name)
                if dataset is not None:
                    st.success(f"Loaded {dataset_name}")
                    st.info(f"Shape: {dataset.shape[0]} rows × {dataset.shape[1]} columns")
        
        else:  # Upload CSV
            uploaded_file = st.file_uploader(
                "Upload CSV file",
                type=['csv'],
                help="Upload a CSV file with your data"
            )
            
            if uploaded_file is not None:
                try:
                    dataset = pd.read_csv(uploaded_file)
                    st.success("File uploaded successfully!")
                    st.info(f"Shape: {dataset.shape[0]} rows × {dataset.shape[1]} columns")
                    default_target = None
                except Exception as e:
                    st.error(f"Error reading file: {str(e)}")
                    dataset = None
        
        # Feature and target selection
        if dataset is not None:
            st.divider()
            st.subheader("🎯 Model Configuration")
            
            # Target selection
            if data_source == "Built-in Dataset":
                target_col = st.selectbox(
                    "Target variable:",
                    [default_target],
                    help="The variable you want to predict"
                )
            else:
                target_col = st.selectbox(
                    "Target variable:",
                    dataset.columns.tolist(),
                    help="The variable you want to predict"
                )
            
            # Feature selection
            feature_options = [col for col in dataset.columns if col != target_col]
            feature_cols = st.multiselect(
                "Features:",
                feature_options,
                default=feature_options[:min(10, len(feature_options))],
                help="Select features to use in the model (or use all)"
            )
            
            if len(feature_cols) == 0:
                st.warning("Please select at least one feature!")
            
            # Alpha range configuration
            st.divider()
            st.subheader("🔧 Alpha Range")
            min_alpha_exp = st.slider(
                "Min log(alpha):",
                -5.0, 2.0, -3.0,
                step=0.1,
                help="Minimum value for log(alpha) in regularization path"
            )
            max_alpha_exp = st.slider(
                "Max log(alpha):",
                -5.0, 2.0, 1.0,
                step=0.1,
                help="Maximum value for log(alpha) in regularization path"
            )
            
            num_alphas = st.slider(
                "Number of alpha values:",
                50, 200, 100,
                help="More values = smoother path but slower computation"
            )
    
    # Main content area
    if dataset is None:
        st.info("👈 Please select or upload a dataset from the sidebar to begin.")
        with st.expander("📖 About Lasso Regression"):
            st.markdown("""
            **Lasso (Least Absolute Shrinkage and Selection Operator)** is a regularization technique for linear regression.
            
            **Key Features:**
            - Adds L1 penalty to the loss function: `Loss = MSE + α × Σ|coefficients|`
            - **Feature Selection**: Automatically sets some coefficients to exactly zero
            - **Sparsity**: Produces models with fewer features, improving interpretability
            - **Regularization**: Prevents overfitting by shrinking coefficients
            
            **When to Use:**
            - When you have many features and suspect many are irrelevant
            - When you want automatic feature selection
            - When interpretability is important
            
            **The Regularization Path:**
            As α (alpha) increases, more coefficients shrink to zero. The path shows how each feature's importance changes.
            """)
        return
    
    if len(feature_cols) == 0:
        st.warning("⚠️ Please select at least one feature from the sidebar.")
        return
    
    # Prepare data
    try:
        X = dataset[feature_cols].copy()
        y = dataset[target_col].copy()
        
        # Handle missing values
        if X.isnull().any().any() or y.isnull().any():
            st.warning("⚠️ Missing values detected. Dropping rows with missing values.")
            mask = ~(X.isnull().any(axis=1) | y.isnull())
            X = X[mask]
            y = y[mask]
        
        # Check for non-numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < len(X.columns):
            non_numeric = set(X.columns) - set(numeric_cols)
            st.warning(f"⚠️ Non-numeric columns removed: {', '.join(non_numeric)}")
            X = X[numeric_cols]
            feature_cols = list(numeric_cols)
        
        if len(feature_cols) == 0:
            st.error("❌ No numeric features available!")
            return
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
    except Exception as e:
        st.error(f"❌ Error preparing data: {str(e)}")
        return
    
    # Compute optimal alpha using LassoCV (for use across tabs)
    with st.spinner("Computing optimal alpha..."):
        default_cv_alphas = np.logspace(min_alpha_exp, max_alpha_exp, 50)
        default_scaler = StandardScaler()
        X_train_scaled_default = default_scaler.fit_transform(X_train)
        lassocv_default = LassoCV(alphas=default_cv_alphas, cv=5, max_iter=2000, random_state=42)
        lassocv_default.fit(X_train_scaled_default, y_train)
        optimal_alpha = lassocv_default.alpha_
        cv_scaler = default_scaler
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Data Overview", 
        "📈 Lasso Path", 
        "🎯 Cross-Validation", 
        "🔮 Predictions", 
        "⚖️ Model Comparison"
    ])
    
    # TAB 1: Data Overview
    with tab1:
        st.header("Data Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Data Preview")
            st.dataframe(dataset.head(10), use_container_width=True)
        
        with col2:
            st.subheader("📊 Basic Statistics")
            st.dataframe(dataset[feature_cols + [target_col]].describe(), use_container_width=True)
        
        st.subheader("📈 Feature Distributions")
        num_features_to_plot = min(6, len(feature_cols))
        cols = st.columns(3)
        
        for idx, feature in enumerate(feature_cols[:num_features_to_plot]):
            with cols[idx % 3]:
                fig = px.histogram(
                    dataset, 
                    x=feature, 
                    nbins=30,
                    title=f"{feature}",
                    color_discrete_sequence=['#1f77b4']
                )
                fig.update_layout(height=250, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
    
    # TAB 2: Lasso Path
    with tab2:
        st.header("Lasso Regularization Path")
        
        with st.expander("ℹ️ What is the Lasso Path?"):
            st.markdown("""
            The **Lasso Path** shows how coefficients change as the regularization parameter α (alpha) increases.
            - **X-axis**: log(α) - the regularization strength
            - **Y-axis**: Coefficient values for each feature
            - **Lines**: Each colored line represents one feature
            - **Zero crossing**: When a line hits zero, that feature is eliminated from the model
            
            **Interpretation:**
            - Features with coefficients that stay non-zero at high α are most important
            - Features that drop to zero early are less important
            - The optimal α balances model complexity and performance
            """)
        
        # Generate alpha values
        alphas = np.logspace(min_alpha_exp, max_alpha_exp, num_alphas)
        
        with st.spinner("Computing Lasso path..."):
            coefs, scaler = compute_lasso_path(X_train, y_train, alphas)
        
        # Create path plot
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set3
        for idx, feature in enumerate(feature_cols):
            fig.add_trace(go.Scatter(
                x=np.log10(alphas),
                y=coefs[:, idx],
                mode='lines',
                name=feature,
                line=dict(color=colors[idx % len(colors)], width=2),
                hovertemplate=f'<b>{feature}</b><br>' +
                            'log(α): %{x:.2f}<br>' +
                            'Coefficient: %{y:.4f}<extra></extra>'
            ))
        
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        
        fig.update_layout(
            title="Lasso Regularization Path",
            xaxis_title="log(α)",
            yaxis_title="Coefficient Value",
            height=600,
            hovermode='closest',
            legend=dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.01),
            template="plotly_white"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Interactive alpha slider
        st.subheader("🎚️ Interactive Alpha Control")
        selected_alpha_exp = st.slider(
            "Select α (log scale):",
            min_value=float(min_alpha_exp),
            max_value=float(max_alpha_exp),
            value=(min_alpha_exp + max_alpha_exp) / 2,
            step=0.01,
            help="Adjust alpha to see how coefficients change"
        )
        
        selected_alpha = 10 ** selected_alpha_exp
        alpha_idx = np.argmin(np.abs(alphas - selected_alpha))
        selected_coefs = coefs[alpha_idx, :]
        
        # Show coefficients at selected alpha
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Selected α", f"{selected_alpha:.6f}")
            st.metric("log(α)", f"{selected_alpha_exp:.2f}")
        
        with col2:
            non_zero_count = np.sum(selected_coefs != 0)
            st.metric("Non-zero Coefficients", f"{non_zero_count} / {len(feature_cols)}")
            st.metric("Features Eliminated", f"{len(feature_cols) - non_zero_count}")
        
        # Coefficient table
        coef_df = pd.DataFrame({
            'Feature': feature_cols,
            'Coefficient': selected_coefs,
            'Status': ['Active' if c != 0 else 'Eliminated' for c in selected_coefs]
        }).sort_values('Coefficient', key=abs, ascending=False)
        
        st.dataframe(coef_df, use_container_width=True, hide_index=True)
    
    # TAB 3: Cross-Validation
    with tab3:
        st.header("Cross-Validation Optimization")
        
        with st.expander("ℹ️ Understanding Cross-Validation"):
            st.markdown("""
            **Cross-Validation (CV)** helps find the optimal α value by:
            1. Splitting data into k folds (typically 5)
            2. Training on k-1 folds, testing on remaining fold
            3. Repeating for all folds and averaging the scores
            
            **The CV Curve:**
            - Shows how model performance (MSE) changes with α
            - The minimum point indicates the optimal α
            - Lower MSE = better predictions
            
            **Why it matters:**
            - Prevents overfitting by testing on unseen data
            - Provides a reliable estimate of model performance
            - Helps select the best regularization strength
            """)
        
        cv_folds = st.slider("CV Folds:", 3, 10, 5, help="Number of cross-validation folds")
        
        with st.spinner("Running LassoCV..."):
            cv_alphas = np.logspace(min_alpha_exp, max_alpha_exp, 50)
            lassocv_model, cv_scores, cv_scaler = compute_lassocv(X_train, y_train, cv_alphas, cv=cv_folds)
        
        # Get optimal alpha from LassoCV
        optimal_alpha = lassocv_model.alpha_
        optimal_idx = np.where(cv_alphas == optimal_alpha)[0]
        if len(optimal_idx) > 0:
            optimal_score = cv_scores[optimal_idx[0]]
        else:
            # If exact match not found, find closest
            optimal_idx = np.argmin(np.abs(cv_alphas - optimal_alpha))
            optimal_score = cv_scores[optimal_idx]
        
        # CV Score plot
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=np.log10(cv_alphas),
            y=cv_scores,
            mode='lines',
            name='CV MSE',
            line=dict(color='#1f77b4', width=3),
            hovertemplate='log(α): %{x:.2f}<br>CV MSE: %{y:.4f}<extra></extra>'
        ))
        
        # Mark optimal point
        fig.add_trace(go.Scatter(
            x=[np.log10(optimal_alpha)],
            y=[optimal_score],
            mode='markers',
            name='Optimal α',
            marker=dict(color='red', size=15, symbol='star'),
            hovertemplate=f'Optimal α: {optimal_alpha:.6f}<br>CV MSE: {optimal_score:.4f}<extra></extra>'
        ))
        
        fig.update_layout(
            title="Cross-Validation Score vs Alpha",
            xaxis_title="log(α)",
            yaxis_title="Mean Squared Error (MSE)",
            height=500,
            hovermode='closest',
            template="plotly_white",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Optimal model metrics
        st.subheader("🎯 Optimal Model Performance")
        
        # Use the trained LassoCV model (already trained on scaled data)
        X_train_scaled = cv_scaler.transform(X_train)
        X_test_scaled = cv_scaler.transform(X_test)
        
        # LassoCV model is already trained, so we can use it directly
        optimal_lasso = lassocv_model
        
        y_train_pred = optimal_lasso.predict(X_train_scaled)
        y_test_pred = optimal_lasso.predict(X_test_scaled)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Optimal α", f"{optimal_alpha:.6f}")
        with col2:
            st.metric("Train R²", f"{r2_score(y_train, y_train_pred):.4f}")
        with col3:
            st.metric("Test R²", f"{r2_score(y_test, y_test_pred):.4f}")
        with col4:
            st.metric("Test RMSE", f"{np.sqrt(mean_squared_error(y_test, y_test_pred)):.4f}")
        
        # Feature importance at optimal alpha
        st.subheader("📊 Feature Importance (Optimal α)")
        importance_df = pd.DataFrame({
            'Feature': feature_cols,
            'Coefficient': optimal_lasso.coef_,
            'Abs Coefficient': np.abs(optimal_lasso.coef_)
        }).sort_values('Abs Coefficient', ascending=False)
        
        importance_df = importance_df[importance_df['Abs Coefficient'] > 0]
        
        if len(importance_df) > 0:
            fig = px.bar(
                importance_df,
                x='Abs Coefficient',
                y='Feature',
                orientation='h',
                title="Feature Importance (Absolute Coefficients)",
                color='Abs Coefficient',
                color_continuous_scale='Blues'
            )
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        st.dataframe(importance_df[['Feature', 'Coefficient']], use_container_width=True, hide_index=True)
    
    # TAB 4: Predictions
    with tab4:
        st.header("🔮 Interactive Predictions")
        
        # Use optimal alpha computed earlier
        X_train_scaled = cv_scaler.transform(X_train)
        X_test_scaled = cv_scaler.transform(X_test)
        
        pred_lasso = Lasso(alpha=optimal_alpha, max_iter=2000)
        pred_lasso.fit(X_train_scaled, y_train)
        
        st.info(f"Using model with α = {optimal_alpha:.6f} (optimal from cross-validation)")
        
        # Create input sliders
        st.subheader("📝 Input Feature Values")
        
        input_values = {}
        cols = st.columns(3)
        
        for idx, feature in enumerate(feature_cols):
            with cols[idx % 3]:
                min_val = float(X[feature].min())
                max_val = float(X[feature].max())
                mean_val = float(X[feature].mean())
                
                input_values[feature] = st.number_input(
                    feature,
                    min_value=min_val,
                    max_value=max_val,
                    value=mean_val,
                    step=(max_val - min_val) / 100,
                    help=f"Range: [{min_val:.2f}, {max_val:.2f}]"
                )
        
        # Make prediction
        input_array = np.array([[input_values[f] for f in feature_cols]])
        input_scaled = cv_scaler.transform(input_array)
        prediction = pred_lasso.predict(input_scaled)[0]
        
        # Display prediction
        st.divider()
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.metric(
                f"Predicted {target_col}",
                f"{prediction:.4f}",
                delta=None
            )
        
        # Show prediction vs actual distribution
        st.subheader("📊 Prediction Context")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(
                dataset,
                x=target_col,
                nbins=50,
                title=f"Distribution of {target_col}",
                color_discrete_sequence=['#1f77b4']
            )
            fig.add_vline(
                x=prediction,
                line_dash="dash",
                line_color="red",
                annotation_text="Your Prediction"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Show where prediction falls in distribution
            percentile = (dataset[target_col] < prediction).mean() * 100
            st.metric("Percentile", f"{percentile:.1f}%")
            st.info(f"Your prediction is higher than {percentile:.1f}% of the data")
    
    # TAB 5: Model Comparison
    with tab5:
        st.header("⚖️ Model Comparison")
        
        with st.expander("ℹ️ Understanding the Comparison"):
            st.markdown("""
            **Lasso vs Ridge vs OLS:**
            - **OLS (Ordinary Least Squares)**: No regularization, can overfit
            - **Ridge**: L2 penalty (squared coefficients), shrinks but doesn't eliminate features
            - **Lasso**: L1 penalty (absolute coefficients), can eliminate features (sparsity)
            
            **Key Differences:**
            - Lasso is better for feature selection
            - Ridge is better when all features are relevant
            - OLS is simplest but most prone to overfitting
            """)
        
        # Prepare scaled data
        scaler_comp = StandardScaler()
        X_train_scaled = scaler_comp.fit_transform(X_train)
        X_test_scaled = scaler_comp.transform(X_test)
        
        # Train models
        models = {
            'Lasso': Lasso(alpha=optimal_alpha, max_iter=2000),
            'Ridge': Ridge(alpha=optimal_alpha),
            'OLS': LinearRegression()
        }
        
        results = []
        
        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_train_pred = model.predict(X_train_scaled)
            y_test_pred = model.predict(X_test_scaled)
            
            n_nonzero = np.sum(model.coef_ != 0) if hasattr(model, 'coef_') else len(feature_cols)
            
            results.append({
                'Model': name,
                'Train R²': r2_score(y_train, y_train_pred),
                'Test R²': r2_score(y_test, y_test_pred),
                'Train RMSE': np.sqrt(mean_squared_error(y_train, y_train_pred)),
                'Test RMSE': np.sqrt(mean_squared_error(y_test, y_test_pred)),
                'Test MAE': mean_absolute_error(y_test, y_test_pred),
                'Non-zero Coefs': n_nonzero,
                'Total Features': len(feature_cols)
            })
        
        results_df = pd.DataFrame(results)
        
        # Display comparison table
        st.subheader("📊 Performance Metrics")
        st.dataframe(results_df, use_container_width=True, hide_index=True)
        
        # Visualization
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(
                results_df,
                x='Model',
                y=['Train R²', 'Test R²'],
                title="R² Score Comparison",
                barmode='group',
                color_discrete_sequence=['#1f77b4', '#ff7f0e']
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(
                results_df,
                x='Model',
                y='Non-zero Coefs',
                title="Number of Non-zero Coefficients",
                color='Model',
                color_discrete_sequence=['#1f77b4', '#ff7f0e', '#2ca02c']
            )
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # Key Insights
        st.subheader("💡 Key Insights")
        
        lasso_r2 = results_df[results_df['Model'] == 'Lasso']['Test R²'].values[0]
        lasso_ncoef = results_df[results_df['Model'] == 'Lasso']['Non-zero Coefs'].values[0]
        ols_r2 = results_df[results_df['Model'] == 'OLS']['Test R²'].values[0]
        
        insights = []
        
        if lasso_ncoef < len(feature_cols):
            insights.append(f"✅ **Feature Selection**: Lasso eliminated {len(feature_cols) - lasso_ncoef} features, keeping only {lasso_ncoef} most important ones.")
        
        if abs(lasso_r2 - ols_r2) < 0.01:
            insights.append(f"✅ **Performance**: Lasso achieves similar performance to OLS ({lasso_r2:.4f} vs {ols_r2:.4f}) with fewer features.")
        elif lasso_r2 > ols_r2:
            insights.append(f"✅ **Better Performance**: Lasso outperforms OLS ({lasso_r2:.4f} vs {ols_r2:.4f}), showing regularization helps.")
        else:
            insights.append(f"ℹ️ **Trade-off**: Lasso has slightly lower R² ({lasso_r2:.4f} vs {ols_r2:.4f}) but uses fewer features, improving interpretability.")
        
        if lasso_ncoef / len(feature_cols) < 0.5:
            insights.append(f"✅ **Sparsity**: Lasso created a sparse model using only {lasso_ncoef / len(feature_cols) * 100:.1f}% of available features.")
        
        for insight in insights:
            st.markdown(insight)
    
    # Footer
    st.divider()
    with st.expander("📖 About This App"):
        st.markdown("""
        **Lasso Path Explorer** is an interactive tool for understanding Lasso Regression.
        
        **Features:**
        - Visualize how coefficients change with regularization strength
        - Find optimal alpha using cross-validation
        - Compare Lasso with Ridge and OLS
        - Make predictions with interactive controls
        
        **Built with:**
        - Streamlit for the interface
        - scikit-learn for machine learning
        - Plotly for interactive visualizations
        
        **Educational Value:**
        This app helps understand:
        - How L1 regularization works
        - The concept of sparsity in machine learning
        - Feature selection through regularization
        - Cross-validation for hyperparameter tuning
        """)

if __name__ == "__main__":
    main()


"""
Analyzer Test Script
Simple test script - tests the DriftAnalyzer class.
"""

import pandas as pd
import numpy as np

# Import Analyzer
from driftimpact.analyzer import DriftAnalyzer


def create_sample_data():
    """Creates sample data for testing."""
    np.random.seed(42)
    
    # Train data
    train = pd.DataFrame({
        'age': np.random.normal(55, 10, 500),
        'income': np.random.exponential(45000, 500),
        'segment': np.random.choice(['A', 'B', 'C'], 500, p=[0.3, 0.5, 0.2])
    })
    train['target'] = (0.3 * train['age'] + np.random.normal(0, 5, 500) > 12).astype(int)
    
    # Score data (with drift)
    score = pd.DataFrame({
        'date': pd.date_range(start='2024-01-01', periods=500, freq='D'),
        'age': np.random.normal(72, 10, 500),  # Mean shift
        'income': np.random.exponential(55000, 500),
        'segment': np.random.choice(['A', 'B', 'C'], 500, p=[0.1, 0.4, 0.5])  # Distribution shift
    })
    score['target'] = (0.1 * score['age'] + np.random.normal(0, 5, 500) > 12).astype(int)
    
    return train, score


if __name__ == "__main__":
    print("="*60)
    print("DRIFT ANALYZER TEST")
    print("="*60)
    
    # Create data
    train, score = create_sample_data()
    print(f"\n✅ Train shape: {train.shape}")
    print(f"✅ Score shape: {score.shape}")
    
    # Create Analyzer
    analyzer = DriftAnalyzer(target_col='target', threshold=0.05)
    print("\n✅ DriftAnalyzer created")
    
    # Full analysis
    print("\n--- Full Analysis ---")
    results = analyzer.full_analysis(
        train_df=train,
        score_df=score,
        time_col='date'
    )
    
    # --- AI ADVISOR ---
    print("\n--- AI Advisor Recommendation ---")
    try:
        # We try to get advice. If Ollama is not running, it will return an error message
        ai_advice = analyzer.get_ai_advice(results, language='tr', model='qwen2.5')
        print(f"🤖 AI Advice received (first 100 chars): {ai_advice[:100]}...")
    except Exception as e:
        print(f"⚠️ Could not get AI Advice: {e}")
        ai_advice = None

    # Create HTML Dashboard with AI Advice
    html_path = analyzer.generate_html_report(
        results, 
        save_dir='./reports',
        report_name='drift_report.html',
        ai_advice=ai_advice
    )
    
    # --- PERFORMANCE IMPACT ANALYSIS ---
    print("\n--- Model Performance Impact Analysis ---")
    
    # 1. Train a simple Churn Model (Logistic Regression)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import LabelEncoder
    
    # Encode categorical data
    le = LabelEncoder()
    train_enc = train.copy()
    score_enc = score.copy()
    
    train_enc['segment'] = le.fit_transform(train['segment'])
    score_enc['segment'] = le.transform(score['segment'])
    
    X_train = train_enc.drop('target', axis=1)
    y_train = train_enc['target']
    
    X_score = score_enc.drop(['target', 'date'], axis=1)
    
    model = LogisticRegression()
    model.fit(X_train, y_train)
    print("✅ Churn Model (Logistic Regression) trained")
    
    # 2. Predictions and features on score data
    # Model's Features + Time column (required for analysis)
    score_features = score_enc.drop('target', axis=1) # including date
    
    # 3. Analyze performance impact
    # Note: providing temporal_drift as drift_results
    impact_df = analyzer.analyze_performance_impact(
        model=model,
        score_df=score_features,
        y_true=score_enc['target'],
        time_col='date',
        drift_results=results.get('temporal_drift'),
        task_type='classification'
    )
    
    print("\n📊 Impact Analysis Results (Head):")
    print(impact_df.head().to_markdown(index=False))
    
    # 4. Visualize
    analyzer.visualize_performance_impact(
        impact_df, 
        metric_name='accuracy',
        save_dir='./reports',
        show_plot=False
    )
    print(f"✅ Performance Impact chart saved: ./reports/performance_impact.png")
    
    print(f"\n🌐 To open the dashboard in browser: open {html_path}")
    print("\n✅ TEST COMPLETED!")

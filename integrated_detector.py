"""
INTEGRATED Fake Review Detection System
Combines basic text analysis with advanced behavioral detection

This integrates:
1. Original fake_review_detector.py (text-based ML)
2. Advanced behavioral/network analysis
3. Unified interface for comprehensive detection
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from datetime import datetime, timedelta
from difflib import SequenceMatcher
import pickle
import warnings
warnings.filterwarnings('ignore')


class IntegratedFakeReviewDetector:
    """
    Complete fake review detection system combining:
    - ML-based text analysis (catches obvious fakes)
    - Behavioral analysis (catches sophisticated paid reviewers)
    - Network analysis (catches review farms)
    - Temporal analysis (catches coordinated campaigns)
    """
    
    def __init__(self):
        # Text-based ML components
        self.vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        
    # ============================================================
    # PART 1: BASIC TEXT-BASED DETECTION (Original System)
    # ============================================================
    
    def extract_text_features(self, text):
        """Extract features from review text"""
        features = {}
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())
        features['avg_word_length'] = np.mean([len(word) for word in text.split()] if text.split() else [0])
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['capital_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0
        features['positive_words'] = sum(1 for word in ['excellent', 'amazing', 'perfect', 'great', 'best', 'wonderful'] if word in text.lower())
        features['negative_words'] = sum(1 for word in ['terrible', 'worst', 'horrible', 'awful', 'bad', 'poor'] if word in text.lower())
        features['first_person'] = sum(1 for word in ['i', 'me', 'my', 'mine'] if word in text.lower().split())
        return features
    
    def prepare_text_data(self, df):
        """Prepare text features for ML model"""
        feature_dicts = [self.extract_text_features(text) for text in df['text']]
        feature_df = pd.DataFrame(feature_dicts)
        text_features = self.vectorizer.fit_transform(df['text']) if not self.is_trained else self.vectorizer.transform(df['text'])
        text_features_dense = text_features.toarray()
        combined_features = np.hstack([text_features_dense, feature_df.values])
        return combined_features
    
    def train_text_model(self, reviews_df):
        """Train the ML model on text features"""
        print("Training text-based ML model...")
        X = self.prepare_text_data(reviews_df)
        y = reviews_df['label'].values
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        y_pred = self.model.predict(X_test)
        print(f"Text Model Accuracy: {accuracy_score(y_test, y_pred):.2%}")
        return self
    
    def predict_single_text(self, review_text):
        """Predict single review using text analysis"""
        if not self.is_trained:
            return None
        
        df = pd.DataFrame({'text': [review_text]})
        features = self.prepare_text_data(df)
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0]
        
        return {
            'text_prediction': 'FAKE' if prediction else 'REAL',
            'text_confidence': float(probability[prediction]),
            'text_fake_prob': float(probability[1]),
            'text_real_prob': float(probability[0])
        }
    
    # ============================================================
    # PART 2: BEHAVIORAL ANALYSIS (Advanced Detection)
    # ============================================================
    
    def analyze_reviewer_behavior(self, user_id, all_reviews_df):
        """
        Analyze reviewer's overall behavior patterns
        Catches paid reviewers who have suspicious activity patterns
        """
        user_reviews = all_reviews_df[all_reviews_df['user_id'] == user_id]
        
        if len(user_reviews) == 0:
            return {'behavioral_score': 0, 'signals': []}
        
        # Calculate time span
        if 'timestamp' in user_reviews.columns:
            days_active = (user_reviews['timestamp'].max() - user_reviews['timestamp'].min()).total_seconds() / 86400
            days_active = max(1, days_active)
        else:
            days_active = 1
        
        # Behavioral metrics
        total_reviews = len(user_reviews)
        reviews_per_day = total_reviews / days_active
        rating_variance = user_reviews['rating'].var() if 'rating' in user_reviews.columns else 0
        
        # Flag suspicious patterns
        signals = []
        suspicion_score = 0
        
        if reviews_per_day > 10:
            signals.append(f"High velocity: {reviews_per_day:.1f} reviews/day")
            suspicion_score += 0.3
        
        if rating_variance < 0.3:
            signals.append("No rating diversity")
            suspicion_score += 0.25
        
        if total_reviews > 50 and days_active < 30:
            signals.append(f"Burst pattern: {total_reviews} reviews in {days_active:.0f} days")
            suspicion_score += 0.25
        
        if 'product_id' in user_reviews.columns:
            unique_products = len(user_reviews['product_id'].unique())
            if unique_products < 3 and total_reviews > 20:
                signals.append("Limited product diversity")
                suspicion_score += 0.2
        
        return {
            'behavioral_score': min(suspicion_score, 1.0),
            'signals': signals,
            'metrics': {
                'total_reviews': total_reviews,
                'reviews_per_day': reviews_per_day,
                'rating_variance': rating_variance
            }
        }
    
    # ============================================================
    # PART 3: TEMPORAL PATTERN ANALYSIS
    # ============================================================
    
    def analyze_temporal_patterns(self, reviews_df):
        """
        Detect suspicious timing patterns in reviews
        Catches coordinated review campaigns
        """
        if 'timestamp' not in reviews_df.columns:
            return {'temporal_score': 0, 'signals': []}
        
        signals = []
        suspicion_score = 0
        
        # Check for velocity spikes (many reviews in short time)
        reviews_df = reviews_df.sort_values('timestamp')
        
        for i in range(len(reviews_df) - 19):  # Look for 20+ reviews
            window_reviews = reviews_df.iloc[i:i+20]
            time_span = (window_reviews['timestamp'].max() - window_reviews['timestamp'].min()).total_seconds() / 3600
            
            if time_span < 6:  # 20 reviews in 6 hours
                signals.append(f"Velocity spike: 20 reviews in {time_span:.1f} hours")
                suspicion_score += 0.4
                break
        
        # Check for work shift pattern
        if len(reviews_df) > 10:
            reviews_df['hour'] = pd.to_datetime(reviews_df['timestamp']).dt.hour
            hourly_dist = reviews_df['hour'].value_counts()
            
            for start_hour in range(24):
                work_hours = [(start_hour + i) % 24 for i in range(8)]
                work_reviews = sum(hourly_dist.get(h, 0) for h in work_hours)
                concentration = work_reviews / len(reviews_df)
                
                if concentration > 0.75:
                    signals.append(f"Work shift pattern: {concentration:.0%} in 8-hour window")
                    suspicion_score += 0.35
                    break
        
        return {
            'temporal_score': min(suspicion_score, 1.0),
            'signals': signals
        }
    
    # ============================================================
    # PART 4: TEMPLATE DETECTION
    # ============================================================
    
    def detect_templates(self, reviews_df):
        """
        Detect if reviews are using templates
        Catches review farms that use scripted content
        """
        if len(reviews_df) < 2:
            return {'template_score': 0, 'signals': []}
        
        reviews = reviews_df['text'].tolist()
        similar_count = 0
        
        # Sample comparison (limit for performance)
        sample_size = min(50, len(reviews))
        for i in range(sample_size):
            for j in range(i+1, sample_size):
                similarity = SequenceMatcher(None, reviews[i], reviews[j]).ratio()
                if similarity > 0.7:
                    similar_count += 1
        
        # Calculate what percentage of pairs are similar
        total_pairs = (sample_size * (sample_size - 1)) / 2
        similarity_rate = similar_count / max(total_pairs, 1)
        
        signals = []
        if similarity_rate > 0.1:
            signals.append(f"Template usage: {similarity_rate:.0%} of reviews are very similar")
        
        return {
            'template_score': min(similarity_rate * 5, 1.0),  # Scale up
            'signals': signals,
            'similar_pairs': similar_count
        }
    
    # ============================================================
    # PART 5: NETWORK ANALYSIS
    # ============================================================
    
    def analyze_reviewer_network(self, reviews_df):
        """
        Build network of reviewers and find suspicious clusters
        Catches coordinated review farms
        """
        if 'user_id' not in reviews_df.columns or 'product_id' not in reviews_df.columns:
            return {'network_score': 0, 'signals': []}
        
        # Build network graph
        G = nx.Graph()
        
        for product_id in reviews_df['product_id'].unique():
            product_reviews = reviews_df[reviews_df['product_id'] == product_id]
            reviewers = product_reviews['user_id'].tolist()
            
            for i in range(len(reviewers)):
                for j in range(i+1, len(reviewers)):
                    if G.has_edge(reviewers[i], reviewers[j]):
                        G[reviewers[i]][reviewers[j]]['weight'] += 1
                    else:
                        G.add_edge(reviewers[i], reviewers[j], weight=1)
        
        # Find suspicious clusters
        signals = []
        suspicion_score = 0
        
        if len(G.nodes()) > 5:
            try:
                communities = nx.community.greedy_modularity_communities(G)
                
                for community in communities:
                    if len(community) >= 5:
                        subgraph = G.subgraph(community)
                        if len(subgraph.edges()) > 0:
                            density = nx.density(subgraph)
                            if density > 0.3:
                                signals.append(f"Suspicious cluster: {len(community)} reviewers highly connected")
                                suspicion_score += 0.5
                                break
            except:
                pass
        
        return {
            'network_score': min(suspicion_score, 1.0),
            'signals': signals
        }
    
    # ============================================================
    # PART 6: INTEGRATED ANALYSIS (COMBINES EVERYTHING!)
    # ============================================================
    
    def analyze_comprehensive(self, review_text=None, product_reviews_df=None, all_reviews_df=None, user_id=None):
        """
        COMPREHENSIVE ANALYSIS - Combines all detection methods
        
        Parameters:
        - review_text: Single review text for analysis
        - product_reviews_df: All reviews for a specific product
        - all_reviews_df: Full dataset for network/behavioral analysis
        - user_id: Specific user to analyze
        
        Returns comprehensive suspicion score and detailed breakdown
        """
        results = {
            'analysis_type': [],
            'scores': {},
            'signals': {},
            'overall_score': 0,
            'verdict': '',
            'confidence': 0
        }
        
        # 1. TEXT ANALYSIS (if single review provided)
        if review_text and self.is_trained:
            text_result = self.predict_single_text(review_text)
            results['scores']['text'] = text_result['text_fake_prob']
            results['signals']['text'] = [f"ML prediction: {text_result['text_prediction']} ({text_result['text_confidence']:.0%} confidence)"]
            results['analysis_type'].append('text')
        
        # 2. BEHAVIORAL ANALYSIS (if user_id and dataset provided)
        if user_id and all_reviews_df is not None:
            behavioral_result = self.analyze_reviewer_behavior(user_id, all_reviews_df)
            results['scores']['behavioral'] = behavioral_result['behavioral_score']
            results['signals']['behavioral'] = behavioral_result['signals']
            results['analysis_type'].append('behavioral')
        
        # 3. TEMPORAL ANALYSIS (if product reviews provided)
        if product_reviews_df is not None and len(product_reviews_df) > 5:
            temporal_result = self.analyze_temporal_patterns(product_reviews_df)
            results['scores']['temporal'] = temporal_result['temporal_score']
            results['signals']['temporal'] = temporal_result['signals']
            results['analysis_type'].append('temporal')
        
        # 4. TEMPLATE DETECTION (if product reviews provided)
        if product_reviews_df is not None and len(product_reviews_df) > 5:
            template_result = self.detect_templates(product_reviews_df)
            results['scores']['template'] = template_result['template_score']
            results['signals']['template'] = template_result['signals']
            results['analysis_type'].append('template')
        
        # 5. NETWORK ANALYSIS (if full dataset provided)
        if all_reviews_df is not None and len(all_reviews_df) > 20:
            network_result = self.analyze_reviewer_network(all_reviews_df)
            results['scores']['network'] = network_result['network_score']
            results['signals']['network'] = network_result['signals']
            results['analysis_type'].append('network')
        
        # Calculate overall suspicion score (weighted average)
        if results['scores']:
            # Weight the scores (text is less reliable than behavioral patterns)
            weights = {
                'text': 0.15,
                'behavioral': 0.25,
                'temporal': 0.20,
                'template': 0.20,
                'network': 0.20
            }
            
            total_weight = sum(weights[t] for t in results['analysis_type'])
            weighted_score = sum(results['scores'][t] * weights[t] for t in results['analysis_type'])
            results['overall_score'] = weighted_score / total_weight if total_weight > 0 else 0
            
            # Confidence increases with more analysis types
            results['confidence'] = len(results['analysis_type']) / 5.0
            
            # Verdict
            if results['overall_score'] > 0.75:
                results['verdict'] = "HIGH RISK - Likely fake review/campaign"
            elif results['overall_score'] > 0.5:
                results['verdict'] = "MODERATE RISK - Suspicious patterns detected"
            elif results['overall_score'] > 0.25:
                results['verdict'] = "LOW RISK - Minor concerns"
            else:
                results['verdict'] = "LEGITIMATE - Appears genuine"
        
        return results
    
    def print_comprehensive_report(self, results):
        """Generate detailed human-readable report"""
        print("\n" + "=" * 70)
        print("COMPREHENSIVE FAKE REVIEW ANALYSIS")
        print("=" * 70)
        
        print(f"\n🎯 OVERALL SUSPICION SCORE: {results['overall_score']:.1%}")
        print(f"📊 ANALYSIS CONFIDENCE: {results['confidence']:.0%} ({len(results['analysis_type'])}/5 methods used)")
        print(f"⚖️  VERDICT: {results['verdict']}")
        
        print("\n" + "-" * 70)
        print("DETAILED BREAKDOWN:")
        print("-" * 70)
        
        for analysis_type in results['analysis_type']:
            score = results['scores'][analysis_type]
            signals = results['signals'][analysis_type]
            
            print(f"\n📌 {analysis_type.upper()} ANALYSIS: {score:.0%} suspicion")
            if signals:
                for signal in signals:
                    print(f"   • {signal}")
            else:
                print(f"   ✓ No issues detected")
        
        print("\n" + "=" * 70)
    
    # ============================================================
    # UTILITY FUNCTIONS
    # ============================================================
    
    def save_model(self, filepath='integrated_model.pkl'):
        """Save the trained model"""
        if not self.is_trained:
            raise Exception("No trained model to save!")
        
        with open(filepath, 'wb') as f:
            pickle.dump({'model': self.model, 'vectorizer': self.vectorizer}, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='integrated_model.pkl'):
        """Load a trained model"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.vectorizer = data['vectorizer']
            self.is_trained = True
        print(f"Model loaded from {filepath}")


# ============================================================
# DEMO & USAGE EXAMPLES
# ============================================================

def generate_sample_data():
    """Generate sample data for demonstration"""
    # Mix of fake and real reviews
    fake_reviews = [
        "AMAZING PRODUCT!!! BEST PURCHASE EVER!!! BUY NOW!!!",
        "Perfect perfect perfect! Everyone should buy this immediately!",
        "Excellent product excellent price excellent seller!!!",
    ] * 7
    
    real_reviews = [
        "I bought this for my office. It works well and the quality seems good. Setup was easy.",
        "Decent product for the price. Been using for two months. Instructions could be clearer.",
        "The product arrived quickly. A bit smaller than expected but does what it should do.",
    ] * 7
    
    # Create DataFrame with additional metadata
    all_texts = fake_reviews + real_reviews
    data = {
        'text': all_texts,
        'label': [1] * len(fake_reviews) + [0] * len(real_reviews),
        'user_id': [f'user_{i%10}' for i in range(len(all_texts))],
        'product_id': ['product_123'] * len(all_texts),
        'rating': [5] * len(fake_reviews) + [4, 3, 4] * 7,
        'timestamp': [datetime.now() - timedelta(hours=i) for i in range(len(all_texts))]
    }
    
    return pd.DataFrame(data)


if __name__ == "__main__":
    print("=" * 70)
    print("INTEGRATED FAKE REVIEW DETECTION SYSTEM")
    print("Combining ML + Behavioral + Network Analysis")
    print("=" * 70)
    
    # Generate sample data
    print("\n📊 Generating sample data...")
    data = generate_sample_data()
    
    # Create and train detector
    detector = IntegratedFakeReviewDetector()
    detector.train_text_model(data)
    
    # Example 1: Analyze a single review with full context
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Single Review Analysis")
    print("=" * 70)
    
    test_review = "AMAZING!!! BEST PRODUCT EVER!!! EVERYONE MUST BUY THIS NOW!!!"
    results = detector.analyze_comprehensive(
        review_text=test_review,
        product_reviews_df=data,
        all_reviews_df=data
    )
    detector.print_comprehensive_report(results)
    
    # Example 2: Analyze specific reviewer
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Reviewer Behavior Analysis")
    print("=" * 70)
    
    results = detector.analyze_comprehensive(
        user_id='user_1',
        all_reviews_df=data,
        product_reviews_df=data[data['user_id'] == 'user_1']
    )
    detector.print_comprehensive_report(results)
    
    # Example 3: Analyze entire product
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Full Product Review Campaign Analysis")
    print("=" * 70)
    
    results = detector.analyze_comprehensive(
        product_reviews_df=data,
        all_reviews_df=data
    )
    detector.print_comprehensive_report(results)
    
    print("\n✅ Integration complete! All detection methods working together.")

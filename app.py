import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import re
import io
import warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import pickle
import os

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean modern CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        color: #2563eb;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #6b7280;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 400;
    }
    .card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        margin-bottom: 1rem;
        border: 1px solid #e5e7eb;
    }
    .critical-card {
        background: linear-gradient(135deg, #fecaca 0%, #fca5a5 100%);
        border-left: 5px solid #dc2626;
    }
    .warning-card {
        background: linear-gradient(135deg, #fed7aa 0%, #fdba74 100%);
        border-left: 5px solid #f97316;
    }
    .safe-card {
        background: linear-gradient(135deg, #bbf7d0 0%, #86efac 100%);
        border-left: 5px solid #22c55e;
    }
    .info-card {
        background: linear-gradient(135deg, #bfdbfe 0%, #93c5fd 100%);
        border-left: 5px solid #3b82f6;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f2937;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.1rem;
    }
    .badge-critical {
        background-color: #fee2e2;
        color: #dc2626;
        border: 1px solid #fecaca;
    }
    .badge-high {
        background-color: #ffedd5;
        color: #ea580c;
        border: 1px solid #fed7aa;
    }
    .badge-medium {
        background-color: #fef3c7;
        color: #d97706;
        border: 1px solid #fde68a;
    }
    .badge-low {
        background-color: #fef9c3;
        color: #ca8a04;
        border: 1px solid #fef08a;
    }
    .badge-safe {
        background-color: #dcfce7;
        color: #16a34a;
        border: 1px solid #bbf7d0;
    }
    .feature-tag {
        background-color: #f3f4f6;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        margin: 0.25rem;
        display: inline-block;
        font-size: 0.9rem;
        color: #4b5563;
        border: 1px solid #e5e7eb;
    }
    .feature-tag-warning {
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #fde68a;
    }
    .feature-tag-danger {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }
    .tab-content {
        padding: 1.5rem 0;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 100%);
    }
    .result-header {
        font-size: 1.8rem;
        font-weight: 600;
        margin-bottom: 1rem;
        color: #1f2937;
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 600;
        color: #374151;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e5e7eb;
    }
</style>
""", unsafe_allow_html=True)


class EmailProcessor:
    """Advanced email processor for phishing detection"""

    def __init__(self):
        # Enhanced phishing keywords
        self.phishing_keywords = [
            'urgent', 'verify', 'security', 'suspended', 'account',
            'immediately', 'click here', 'password', 'login', 'update',
            'confirm', 'bank', 'paypal', 'amazon', 'ebay', 'irs', 'tax',
            'unusual activity', 'suspicious', 'warning', 'alert',
            'limited time', 'offer', 'free', 'winner', 'prize', 'lottery',
            'inheritance', 'investment', 'opportunity', 'guaranteed',
            'risk-free', 'act now', 'don\'t miss', 'last chance',
            'verify your account', 'account verification', 'security alert',
            'unauthorized access', 'click below', 'secure your account',
            'identity verification', 'password reset', 'login attempt',
            'account locked', 'account restricted', 'urgent action required',
            'dear customer', 'dear user', 'dear member', 'dear account holder',
            'reactivate', 'restore', 'reinstate', 'recover', 'validate',
            'authenticate', 'credentials', 'social security', 'ssn',
            'credit card', 'bank details', 'personal information', 'confidential',
            'phishing', 'scam', 'fraud', 'hoax', 'deceptive', 'misleading'
        ]

        # Urgent language indicators
        self.urgent_words = ['urgent', 'immediately', 'now', 'asap', 'right away',
                             'hurry', 'limited time', 'act now', 'don\'t wait',
                             'right now', 'today', 'within 24 hours', 'last chance',
                             'final warning', 'time sensitive', 'expires soon',
                             'deadline', 'expiration', 'terminate', 'suspend',
                             'close', 'shut down', 'block', 'restrict', 'limit']

        # Suspicious domains
        self.suspicious_domains = [
            'verify-', 'secure-', 'login-', 'account-', 'update-',
            'confirm-', 'validation-', 'authentication-', 'bank-',
            'paypal-', 'amazon-', 'microsoft-', 'google-', 'apple-',
            'facebook-', 'instagram-', 'twitter-', 'netflix-', 'spotify-',
            'chase-', 'wellsfargo-', 'bankofamerica-', 'citibank-', 'hsbc-',
            'securelogin', 'verifyaccount', 'accountlogin', 'loginsecure'
        ]

        # Suspicious TLDs
        self.suspicious_tlds = ['.xyz', '.top', '.club', '.site', '.online',
                                '.click', '.link', '.website', '.space', '.tech',
                                '.info', '.biz', '.review', '.download', '.win',
                                '.gq', '.ml', '.cf', '.ga', '.tk', '.pw', '.cc']

        # Personal information keywords
        self.personal_info_keywords = [
            'social security', 'ssn', 'credit card', 'bank account',
            'date of birth', 'dob', 'address', 'phone number',
            'mother\'s maiden', 'password', 'username', 'pin',
            'driver\'s license', 'passport', 'security question',
            'answer', 'birth date', 'home address', 'work address',
            'email password', 'account number', 'routing number',
            'debit card', 'credit card number', 'cvv', 'expiration'
        ]

    def extract_features(self, email_text):
        """Extract comprehensive features from email text"""
        text_lower = email_text.lower()

        # 1. Keyword-based features
        keyword_matches = sum(1 for keyword in self.phishing_keywords if keyword in text_lower)
        urgent_count = sum(1 for word in self.urgent_words if word in text_lower)

        # 2. Structural features
        exclamation_count = email_text.count('!')
        question_count = email_text.count('?')
        dollar_count = email_text.count('$')
        percent_count = email_text.count('%')

        # 3. URL analysis
        url_pattern = r'https?://[^\s]+'
        urls = re.findall(url_pattern, email_text)

        suspicious_urls = []
        suspicious_domain_count = 0
        suspicious_tld_count = 0
        ip_url_count = 0

        for url in urls:
            url_lower = url.lower()
            # Check for IP addresses in URLs
            if re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url):
                ip_url_count += 1

            # Check for suspicious domains
            if any(domain in url_lower for domain in self.suspicious_domains):
                suspicious_urls.append(url)
                suspicious_domain_count += 1

            # Check for suspicious TLDs
            if any(url_lower.endswith(tld) for tld in self.suspicious_tlds):
                suspicious_tld_count += 1

        # 4. HTML and formatting
        has_html = bool(re.search(r'<[^>]+>', email_text))
        html_tag_count = len(re.findall(r'<[^>]+>', email_text))

        # 5. Text characteristics
        words = email_text.split()
        word_count = len(words)
        char_count = len(email_text)

        # Count ALL-CAPS words (more than 1 character)
        all_caps_count = sum(1 for word in words if word.isupper() and len(word) > 1)

        # Count mixed case (like MiXeDcAsE)
        mixed_case_count = sum(1 for word in words if not word.isupper() and not word.islower() and len(word) > 2)

        # Average word length
        avg_word_length = sum(len(word) for word in words) / word_count if word_count > 0 else 0

        # 6. Personal information requests
        personal_info_count = sum(1 for kw in self.personal_info_keywords if kw in text_lower)

        # 7. Email structure indicators
        has_greeting = any(greet in text_lower[:100] for greet in ['dear', 'hello', 'hi ', 'greetings'])
        has_signature = any(sig in text_lower[-200:] for sig in ['regards', 'sincerely', 'thank you', 'best'])

        # 8. Suspicious patterns
        has_misspelled_brands = any(brand in text_lower for brand in
                                    ['paypall', 'amaz0n', 'micorsoft', 'gooogle', 'facebok'])

        # Found keywords
        found_keywords = [kw for kw in self.phishing_keywords if kw in text_lower][:15]

        return {
            # Keyword features
            'spam_word_matches': keyword_matches,
            'urgent_keywords': urgent_count,

            # Punctuation features
            'exclamation_marks': exclamation_count,
            'question_marks': question_count,
            'dollar_signs': dollar_count,
            'percent_signs': percent_count,

            # URL features
            'has_links': len(urls) > 0,
            'link_count': len(urls),
            'suspicious_urls': suspicious_urls,
            'suspicious_domain_count': suspicious_domain_count,
            'suspicious_tld_count': suspicious_tld_count,
            'ip_url_count': ip_url_count,

            # HTML features
            'has_html': has_html,
            'html_tag_count': html_tag_count,

            # Text features
            'all_caps_words': all_caps_count,
            'mixed_case_words': mixed_case_count,
            'word_count': word_count,
            'char_count': char_count,
            'avg_word_length': avg_word_length,

            # Personal info features
            'personal_info_requests': personal_info_count,

            # Structure features
            'has_greeting': has_greeting,
            'has_signature': has_signature,

            # Pattern features
            'has_misspelled_brands': has_misspelled_brands,

            # Found items
            'found_spam_words': found_keywords
        }

    def calculate_rule_based_probability(self, features):
        """Calculate phishing probability based on rules"""
        score = 0

        # 1. Keyword scores (max 25)
        score += min(features['spam_word_matches'] * 1.5, 15)
        score += min(features['urgent_keywords'] * 2, 10)

        # 2. Punctuation scores (max 15)
        score += min(features['exclamation_marks'] * 0.5, 5)
        if features['exclamation_marks'] > 5:
            score += 5
        if features['dollar_signs'] > 0:
            score += 3
        if features['percent_signs'] > 0:
            score += 2

        # 3. URL scores (max 30)
        if features['has_links']:
            score += 5
            score += min(features['link_count'] * 1.5, 10)
            score += min(features['suspicious_domain_count'] * 3, 10)
            score += min(features['suspicious_tld_count'] * 2, 5)
            score += min(features['ip_url_count'] * 4, 10)

        # 4. Text characteristics (max 15)
        score += min(features['all_caps_words'] * 0.3, 5)
        score += min(features['mixed_case_words'] * 0.2, 3)
        if features['avg_word_length'] > 7:
            score += 2
        if features['word_count'] < 50:
            score += 3  # Very short emails are suspicious

        # 5. Personal info (max 10)
        score += min(features['personal_info_requests'] * 3, 10)

        # 6. Structure indicators (max 10)
        if not features['has_greeting'] and features['word_count'] > 100:
            score += 3
        if not features['has_signature'] and features['word_count'] > 150:
            score += 2
        if features['has_misspelled_brands']:
            score += 5

        # 7. HTML content (max 5)
        if features['has_html']:
            score += min(features['html_tag_count'] * 0.1, 5)

        # Normalize to 0-1 probability
        probability = min(score / 100, 0.99)

        # Adjust based on strong indicators
        if (features['spam_word_matches'] >= 8 or
                features['suspicious_domain_count'] >= 3 or
                features['personal_info_requests'] >= 2):
            probability = max(probability, 0.7)

        return round(probability, 3)

    def analyze_email(self, email_text):
        """Analyze email for phishing indicators"""
        features = self.extract_features(email_text)
        probability = self.calculate_rule_based_probability(features)

        # Determine risk level
        if probability >= 0.8:
            risk_level = "CRITICAL"
            risk_color = "#dc2626"
            risk_class = "critical"
        elif probability >= 0.65:
            risk_level = "HIGH"
            risk_color = "#ea580c"
            risk_class = "high"
        elif probability >= 0.5:
            risk_level = "MEDIUM"
            risk_color = "#d97706"
            risk_class = "medium"
        elif probability >= 0.3:
            risk_level = "LOW"
            risk_color = "#ca8a04"
            risk_class = "low"
        else:
            risk_level = "SAFE"
            risk_color = "#16a34a"
            risk_class = "safe"

        return {
            'is_phishing': probability > 0.5,
            'probability': probability,
            'risk_level': risk_level,
            'risk_color': risk_color,
            'risk_class': risk_class,
            'features': features
        }


class MLPhishingDetector:
    """Machine Learning-based phishing detector"""

    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.available = False
        self.model_name = "ML Model"

        # Try to load or create model
        try:
            self._initialize_model()
            self.available = True
        except Exception as e:
            st.warning(f"ML model not available: {e}. Using rule-based only.")

    def _initialize_model(self):
        """Initialize or load ML model"""
        # Create simple TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )

        # Create simple logistic regression model
        self.model = LogisticRegression(max_iter=1000)

        # Train on some synthetic data
        self._train_with_synthetic_data()

    def _train_with_synthetic_data(self):
        """Train model with synthetic phishing/non-phishing examples"""
        # Synthetic phishing examples
        phishing_examples = [
            "URGENT: Your account will be suspended! Click here to verify: http://fake-bank.com",
            "You've won $1,000,000! Send your bank details to claim your prize.",
            "Security alert: Unusual login detected. Verify your identity immediately.",
            "Your PayPal account needs verification. Click the link to avoid suspension.",
            "Limited time offer: Free iPhone! Just provide your credit card for shipping.",
            "Dear customer, we detected suspicious activity. Login to secure your account.",
            "Final warning: Your email will be deleted in 24 hours. Click to confirm.",
            "Tax refund available! Provide your social security number to claim.",
            "Your Netflix subscription is expiring. Update payment information now.",
            "Bank account verification required. Submit your details immediately."
        ]

        # Synthetic non-phishing examples
        non_phishing_examples = [
            "Hi team, meeting at 2 PM tomorrow in conference room B.",
            "Please find attached the quarterly report for your review.",
            "Reminder: Project deadline is next Friday. Please submit your work.",
            "The office will be closed on Monday for the holiday.",
            "Welcome to our service! Here's how to get started.",
            "Your order #12345 has been shipped. Tracking number: XYZ789.",
            "Monthly newsletter: Latest updates and company news.",
            "Password reset confirmation: Your password was changed successfully.",
            "Thank you for your application. We will review it and get back to you.",
            "Invitation: Company picnic this Saturday at Central Park."
        ]

        # Prepare training data
        X = phishing_examples + non_phishing_examples
        y = [1] * len(phishing_examples) + [0] * len(non_phishing_examples)

        # Vectorize and train
        X_vec = self.vectorizer.fit_transform(X)
        self.model.fit(X_vec, y)

    def predict(self, text):
        """Predict if text is phishing using ML"""
        if not self.available:
            return {
                'is_phishing_ml': False,
                'ml_phishing_prob': 0.0,
                'ml_safe_prob': 0.0,
                'ml_confidence': 0.0
            }

        try:
            # Vectorize text
            X_vec = self.vectorizer.transform([text])

            # Get prediction probabilities
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X_vec)[0]
                phishing_prob = probabilities[1] if len(probabilities) > 1 else 0.0
            else:
                prediction = self.model.predict(X_vec)[0]
                phishing_prob = float(prediction)

            safe_prob = 1 - phishing_prob

            return {
                'is_phishing_ml': phishing_prob > 0.5,
                'ml_phishing_prob': round(phishing_prob, 3),
                'ml_safe_prob': round(safe_prob, 3),
                'ml_confidence': round(max(phishing_prob, safe_prob), 3)
            }
        except Exception as e:
            return {
                'is_phishing_ml': False,
                'ml_phishing_prob': 0.0,
                'ml_safe_prob': 0.0,
                'ml_confidence': 0.0
            }


class PhishingDetectorApp:
    def __init__(self):
        self.processor = EmailProcessor()
        self.ml_detector = MLPhishingDetector()
        self.initialize_session_state()

    def initialize_session_state(self):
        """Initialize session state variables"""
        if 'analysis_history' not in st.session_state:
            st.session_state.analysis_history = []
        if 'current_email' not in st.session_state:
            st.session_state.current_email = None
        if 'current_result' not in st.session_state:
            st.session_state.current_result = None
        if 'use_ml_model' not in st.session_state:
            st.session_state.use_ml_model = self.ml_detector.available
        if 'model_fusion' not in st.session_state:
            st.session_state.model_fusion = 'Weighted Ensemble'

    def run(self):
        """Main application runner"""
        st.markdown('<h1 class="main-title">Phishing Email Detector</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p class="subtitle">Advanced phishing detection using rule-based analysis and machine learning</p>',
            unsafe_allow_html=True)

        # Sidebar
        with st.sidebar:
            st.markdown("### Settings")

            detection_mode = st.radio(
                "Detection Mode:",
                ["Single Email", "Batch Analysis", "Dashboard"],
                label_visibility="collapsed"
            )

            st.markdown("---")
            st.markdown("#### Detection Settings")

            if self.ml_detector.available:
                st.session_state.use_ml_model = st.checkbox(
                    "Enable Machine Learning",
                    value=True,
                    help="Use ML model for enhanced detection"
                )

                if st.session_state.use_ml_model:
                    st.session_state.model_fusion = st.selectbox(
                        "Detection Strategy",
                        ["Weighted Ensemble", "ML Only", "Rules Only", "Average"],
                        help="How to combine rule-based and ML results"
                    )

            confidence_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.5,
                max_value=0.95,
                value=0.7,
                step=0.05,
                help="Adjust detection sensitivity"
            )

            st.markdown("---")
            st.markdown("#### Statistics")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Analyses", len(st.session_state.analysis_history))
            with col2:
                if st.session_state.analysis_history:
                    phishing_count = sum(1 for item in st.session_state.analysis_history
                                         if item.get('is_phishing_final', False))
                    st.metric("Phishing", phishing_count)

        # Main content based on selection
        if detection_mode == "Single Email":
            self.single_email_analysis(confidence_threshold)
        elif detection_mode == "Batch Analysis":
            self.batch_analysis()
        else:  # Dashboard
            self.dashboard()

    def fuse_predictions(self, rule_result, ml_result):
        """Fuse rule-based and ML predictions"""
        strategies = {
            'Weighted Ensemble': {
                'is_phishing': (rule_result['probability'] * 0.4 + ml_result['ml_phishing_prob'] * 0.6) > 0.5,
                'probability': rule_result['probability'] * 0.4 + ml_result['ml_phishing_prob'] * 0.6,
                'confidence': max(rule_result['probability'], ml_result['ml_confidence'])
            },
            'ML Only': {
                'is_phishing': ml_result['is_phishing_ml'],
                'probability': ml_result['ml_phishing_prob'],
                'confidence': ml_result['ml_confidence']
            },
            'Rules Only': {
                'is_phishing': rule_result['is_phishing'],
                'probability': rule_result['probability'],
                'confidence': rule_result['probability']
            },
            'Average': {
                'is_phishing': (rule_result['probability'] + ml_result['ml_phishing_prob']) / 2 > 0.5,
                'probability': (rule_result['probability'] + ml_result['ml_phishing_prob']) / 2,
                'confidence': (rule_result['probability'] + ml_result['ml_confidence']) / 2
            }
        }

        strategy = strategies.get(st.session_state.model_fusion, strategies['Weighted Ensemble'])

        return {
            'is_phishing_final': strategy['is_phishing'],
            'probability_final': strategy['probability'],
            'confidence_final': strategy['confidence'],
            'rule_based': rule_result,
            'ml_based': ml_result,
            'fusion_strategy': st.session_state.model_fusion
        }

    def single_email_analysis(self, confidence_threshold):
        """Single email analysis interface"""
        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.markdown("### Email Input")

            with st.container():
                # Only two input methods now
                input_method = st.radio(
                    "Input Method:",
                    ["Paste Text", "Upload File"],
                    horizontal=True,
                    label_visibility="collapsed"
                )

                email_text = ""

                if input_method == "Paste Text":
                    default_email = """Dear Customer,

URGENT SECURITY ALERT: Unusual activity detected on your account!

We have noticed suspicious login attempts on your account from an unrecognized device in a different location. 
To protect your account from unauthorized access, you must VERIFY your identity IMMEDIATELY.

Click here to verify now: https://secure-verify-account.xyz/login

This is TIME SENSITIVE! Your account will be SUSPENDED in 24 hours if you don't take action NOW!

We need you to confirm your:
- Full name
- Date of birth
- Social Security Number
- Bank account details

Don't miss this important security update!

Best regards,
Security Team
National Bank

P.S. This is a TEST email for phishing detection demonstration."""

                    email_text = st.text_area(
                        "Paste email content here:",
                        height=300,
                        value=default_email,
                        label_visibility="collapsed"
                    )

                else:  # Upload File
                    uploaded_file = st.file_uploader(
                        "Upload email file",
                        type=['txt', 'eml', 'html'],
                        label_visibility="collapsed"
                    )

                    if uploaded_file is not None:
                        try:
                            email_text = uploaded_file.getvalue().decode('utf-8')
                        except Exception as e:
                            st.error(f"Error reading file: {e}")

                analyze_button = st.button(
                    "Analyze Email",
                    type="primary",
                    use_container_width=True,
                    disabled=not email_text.strip()
                )

        with col2:
            st.markdown("### Analysis Results")

            if analyze_button and email_text:
                with st.spinner("Analyzing email..."):
                    # Progress bar
                    progress_bar = st.progress(0)

                    # Rule-based analysis
                    progress_bar.progress(30)
                    rule_result = self.processor.analyze_email(email_text)

                    # ML analysis
                    ml_result = None
                    if st.session_state.use_ml_model and self.ml_detector.available:
                        progress_bar.progress(60)
                        ml_result = self.ml_detector.predict(email_text)

                    # Fuse results
                    progress_bar.progress(90)
                    if ml_result and st.session_state.use_ml_model:
                        final_result = self.fuse_predictions(rule_result, ml_result)
                    else:
                        final_result = {
                            'is_phishing_final': rule_result['is_phishing'],
                            'probability_final': rule_result['probability'],
                            'confidence_final': rule_result['probability'],
                            'rule_based': rule_result,
                            'ml_based': None,
                            'fusion_strategy': 'Rules Only'
                        }

                    progress_bar.progress(100)

                    st.session_state.current_email = email_text
                    st.session_state.current_result = final_result

                    self.display_results(final_result, confidence_threshold)

            elif st.session_state.current_result:
                self.display_results(st.session_state.current_result, confidence_threshold)
            else:
                st.info("Enter an email to begin analysis")

    def display_results(self, result, threshold):
        """Display analysis results"""
        is_phishing = result['is_phishing_final']
        probability = result['probability_final']
        rule_result = result['rule_based']
        ml_result = result['ml_based']

        # Save to history
        history_entry = {
            'timestamp': pd.Timestamp.now(),
            'is_phishing_final': is_phishing,
            'probability_final': probability,
            'rule_probability': rule_result['probability'],
            'rule_is_phishing': rule_result['is_phishing'],
            'rule_risk_level': rule_result['risk_level'],
            'fusion_strategy': result['fusion_strategy']
        }

        if ml_result:
            history_entry.update({
                'ml_probability': ml_result['ml_phishing_prob'],
                'ml_is_phishing': ml_result['is_phishing_ml'],
                'ml_confidence': ml_result['ml_confidence']
            })

        st.session_state.analysis_history.append(history_entry)

        # Results header
        risk_level = rule_result.get('risk_level', 'UNKNOWN')
        risk_color = rule_result.get('risk_color', '#6b7280')
        risk_class = rule_result.get('risk_class', '')

        # Risk card
        if is_phishing and probability >= threshold:
            st.markdown(f"""
            <div class="card critical-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <h3 style="margin: 0; color: #dc2626;">CRITICAL RISK</h3>
                        <p style="margin: 0.5rem 0 0 0; color: #7f1d1d;">Phishing detected with {probability:.1%} confidence</p>
                    </div>
                    <span class="badge badge-critical">{risk_level}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        elif probability >= 0.4:
            st.markdown(f"""
            <div class="card warning-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <h3 style="margin: 0; color: #ea580c;">SUSPICIOUS CONTENT</h3>
                        <p style="margin: 0.5rem 0 0 0; color: #9a3412;">Risk level: {risk_level}</p>
                    </div>
                    <span class="badge badge-{risk_class}">{risk_level}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="card safe-card">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <h3 style="margin: 0; color: #16a34a;">LIKELY SAFE</h3>
                        <p style="margin: 0.5rem 0 0 0; color: #166534;">Low risk indicators detected</p>
                    </div>
                    <span class="badge badge-safe">{risk_level}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Confidence meter
        with st.container():
            st.markdown("#### Detection Confidence")
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Phishing Confidence", 'font': {'size': 16}},
                gauge={
                    'axis': {'range': [None, 100], 'tickwidth': 1},
                    'bar': {'color': "#2563eb"},
                    'steps': [
                        {'range': [0, 30], 'color': "#dcfce7"},
                        {'range': [30, 70], 'color': "#fef3c7"},
                        {'range': [70, 100], 'color': "#fee2e2"}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 3},
                        'thickness': 0.8,
                        'value': threshold * 100
                    }
                }
            ))
            fig.update_layout(height=250, margin=dict(t=50, b=20))
            st.plotly_chart(fig, use_container_width=True)

        # Model comparison
        if ml_result:
            with st.container():
                st.markdown("#### Model Comparison")
                fig = go.Figure()

                fig.add_trace(go.Bar(
                    name='Rule-Based',
                    x=['Detection Score'],
                    y=[rule_result['probability']],
                    marker_color='#10b981',
                    text=[f"{rule_result['probability']:.1%}"],
                    textposition='auto',
                ))

                fig.add_trace(go.Bar(
                    name='Machine Learning',
                    x=['Detection Score'],
                    y=[ml_result['ml_phishing_prob']],
                    marker_color='#f59e0b',
                    text=[f"{ml_result['ml_phishing_prob']:.1%}"],
                    textposition='auto',
                ))

                fig.add_trace(go.Bar(
                    name='Final Score',
                    x=['Detection Score'],
                    y=[probability],
                    marker_color='#3b82f6',
                    text=[f"{probability:.1%}"],
                    textposition='auto',
                ))

                fig.update_layout(
                    height=300,
                    showlegend=True,
                    yaxis_title='Probability',
                    yaxis_range=[0, 1],
                    plot_bgcolor='white'
                )

                st.plotly_chart(fig, use_container_width=True)

        # Detailed analysis
        self.display_detailed_analysis(rule_result)

    def display_detailed_analysis(self, rule_result):
        """Display detailed analysis"""
        features = rule_result['features']

        st.markdown("#### Detailed Analysis")

        # Create tabs for different analysis sections
        tab1, tab2, tab3 = st.tabs(["Features", "Visualization", "Recommendations"])

        with tab1:
            # Key metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Phishing Keywords", features.get('spam_word_matches', 0))
            with col2:
                st.metric("Urgent Words", features.get('urgent_keywords', 0))
            with col3:
                st.metric("Suspicious Links", features.get('link_count', 0))
            with col4:
                st.metric("Info Requests", features.get('personal_info_requests', 0))

            # Additional metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Exclamation Marks", features.get('exclamation_marks', 0))
            with col2:
                st.metric("Suspicious Domains", features.get('suspicious_domain_count', 0))
            with col3:
                st.metric("ALL-CAPS Words", features.get('all_caps_words', 0))
            with col4:
                st.metric("Email Length", f"{features.get('word_count', 0):,} words")

            # Found spam words
            if features.get('found_spam_words'):
                st.markdown("##### Suspicious Keywords")
                spam_words = features['found_spam_words'][:20]
                tags_html = "".join([
                    f"<span class='feature-tag {'feature-tag-danger' if i < 5 else 'feature-tag-warning' if i < 10 else ''}'>{word}</span>"
                    for i, word in enumerate(spam_words)
                ])
                st.markdown(f"<div style='margin-top: 1rem;'>{tags_html}</div>", unsafe_allow_html=True)

        with tab2:
            # Word cloud
            col1, col2 = st.columns([2, 1])

            with col1:
                if st.session_state.current_email:
                    wordcloud = WordCloud(
                        width=800,
                        height=400,
                        background_color='white',
                        colormap='RdYlBu_r',
                        max_words=100,
                        stopwords=None
                    ).generate(st.session_state.current_email)

                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis('off')
                    ax.set_title('Keyword Distribution', fontsize=14, pad=20)
                    st.pyplot(fig)

            with col2:
                # Risk factors
                st.markdown("##### Risk Factors")
                risk_factors = {
                    "Keywords": min(features.get('spam_word_matches', 0) * 1.5, 15),
                    "Urgency": min(features.get('urgent_keywords', 0) * 2, 10),
                    "Links": min(features.get('link_count', 0) * 2, 10),
                    "Personal Info": min(features.get('personal_info_requests', 0) * 3, 10)
                }

                for factor, score in risk_factors.items():
                    st.progress(score / 15, text=f"{factor}: {score:.1f}")

        with tab3:
            probability = rule_result['probability']

            if probability >= 0.7:
                st.markdown("""
                ##### 🚨 Immediate Actions Required:
                - **DO NOT CLICK** any links in this email
                - **DO NOT DOWNLOAD** any attachments
                - **DO NOT REPLY** with personal information
                - **MARK AS SPAM** in your email client
                - **DELETE** the email immediately

                ##### 🛡️ Protective Measures:
                - Report this email as phishing to your email provider
                - Verify any claims by contacting the organization directly
                - Change passwords if you've already interacted with the email
                - Enable two-factor authentication on your accounts
                - Monitor accounts for suspicious activity
                """)
            elif probability >= 0.4:
                st.markdown("""
                ##### ⚠️ Caution Advised:
                - **Verify sender** email address carefully
                - **Hover over links** to see actual URLs before clicking
                - **Avoid attachments** from unknown senders
                - **Check for spelling** and grammar mistakes

                ##### 🔍 Verification Steps:
                - Contact the sender through official channels to verify
                - Check the organization's official website for announcements
                - Use a search engine to look up the email content
                - When in doubt, delete the email
                """)
            else:
                st.markdown("""
                ##### ✅ General Safety Tips:
                - **Always verify** sender email addresses
                - **Hover over links** before clicking to see actual URLs
                - **Be cautious** with unexpected attachments
                - **Use unique passwords** for different accounts
                - **Enable two-factor authentication** whenever possible

                ##### 🛡️ Preventive Measures:
                - Use email filtering and spam protection
                - Regularly review account activity
                - Stay informed about current phishing threats
                - Report suspicious emails to help protect others
                """)

    def batch_analysis(self):
        """Batch email analysis interface"""
        st.markdown("### Batch Email Analysis")

        with st.container():
            uploaded_files = st.file_uploader(
                "Upload multiple text files",
                type=['txt'],
                accept_multiple_files=True,
                help="Select .txt files containing email content"
            )

            if uploaded_files and st.button("Analyze All Files", type="primary"):
                results = []
                progress_bar = st.progress(0)

                for i, uploaded_file in enumerate(uploaded_files):
                    try:
                        email_content = uploaded_file.getvalue().decode('utf-8')
                        result = self.processor.analyze_email(email_content)

                        results.append({
                            'filename': uploaded_file.name,
                            'is_phishing': result['is_phishing'],
                            'probability': result['probability'],
                            'risk_level': result['risk_level'],
                            'keywords': result['features'].get('spam_word_matches', 0),
                            'urgent_words': result['features'].get('urgent_keywords', 0),
                            'links': result['features'].get('link_count', 0),
                            'word_count': result['features'].get('word_count', 0)
                        })
                    except Exception as e:
                        results.append({
                            'filename': uploaded_file.name,
                            'error': str(e),
                            'is_phishing': False,
                            'probability': 0,
                            'risk_level': 'ERROR'
                        })

                    progress_bar.progress((i + 1) / len(uploaded_files))

                # Display results
                if results:
                    df = pd.DataFrame(results)

                    # Summary
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Total Files", len(df))
                    with col2:
                        phishing_count = df['is_phishing'].sum()
                        st.metric("Phishing", phishing_count)
                    with col3:
                        safe_count = len(df) - phishing_count
                        st.metric("Safe", safe_count)
                    with col4:
                        avg_prob = df['probability'].mean()
                        st.metric("Avg Probability", f"{avg_prob:.1%}")

                    # Results table
                    st.dataframe(df, use_container_width=True, hide_index=True)

                    # Export
                    csv = df.to_csv(index=False)
                    st.download_button(
                        "Download Results",
                        data=csv,
                        file_name="phishing_analysis.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

    def dashboard(self):
        """Dashboard view"""
        st.markdown("### Analysis Dashboard")

        if not st.session_state.analysis_history:
            st.info("No analysis history available. Analyze some emails first!")
            return

        # Convert history to DataFrame
        history_df = pd.DataFrame(st.session_state.analysis_history)

        # Overall stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Analyses", len(history_df))
        with col2:
            phishing_count = history_df['is_phishing_final'].sum()
            st.metric("Phishing", phishing_count)
        with col3:
            safe_count = len(history_df) - phishing_count
            st.metric("Safe", safe_count)
        with col4:
            detection_rate = phishing_count / len(history_df) if len(history_df) > 0 else 0
            st.metric("Detection Rate", f"{detection_rate:.1%}")

        # Charts
        col1, col2 = st.columns(2)

        with col1:
            # Probability distribution
            fig = px.histogram(
                history_df,
                x='probability_final',
                nbins=20,
                title='Detection Probability Distribution',
                color='is_phishing_final',
                color_discrete_map={True: '#ef4444', False: '#10b981'},
                opacity=0.8
            )
            fig.update_layout(bargap=0.1, plot_bgcolor='white')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Risk level distribution
            if 'rule_risk_level' in history_df.columns:
                risk_counts = history_df['rule_risk_level'].value_counts().reset_index()
                risk_counts.columns = ['Risk Level', 'Count']

                fig = px.pie(
                    risk_counts,
                    values='Count',
                    names='Risk Level',
                    title='Risk Level Distribution',
                    color='Risk Level',
                    color_discrete_map={
                        'CRITICAL': '#dc2626',
                        'HIGH': '#ea580c',
                        'MEDIUM': '#d97706',
                        'LOW': '#ca8a04',
                        'SAFE': '#16a34a'
                    }
                )
                fig.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig, use_container_width=True)

        # Recent analyses
        st.markdown("#### Recent Analyses")
        recent_df = history_df.sort_values('timestamp', ascending=False).head(10)
        st.dataframe(
            recent_df[['timestamp', 'is_phishing_final', 'probability_final', 'rule_risk_level']],
            use_container_width=True,
            hide_index=True
        )


def main():
    app = PhishingDetectorApp()
    app.run()


if __name__ == "__main__":
    main()
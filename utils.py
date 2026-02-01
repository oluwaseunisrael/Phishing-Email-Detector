import re
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import numpy as np
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


class EmailProcessor:
    def __init__(self, spam_wordlist_path="spam_wordlist.txt"):
        # Initialize NLTK components
        self.stemmer = PorterStemmer()
        self.sia = SentimentIntensityAnalyzer()

        # Load stopwords
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            nltk.download('stopwords', quiet=True)
            nltk.download('punkt', quiet=True)
            self.stop_words = set(stopwords.words('english'))

        # Load spam wordlist
        self.spam_words = self.load_spam_wordlist(spam_wordlist_path)

        # Urgency keywords
        self.urgency_keywords = [
            'urgent', 'immediate', 'asap', 'right now', 'now', 'today',
            'instant', 'quick', 'fast', 'hurry', 'limited time', 'last chance',
            'expire', 'deadline', 'final notice', 'action required', 'verify now',
            'confirm now', 'update now', 'reactivate', 'suspended', 'locked',
            'terminated', 'closed', 'shut down', 'verify immediately'
        ]

        # Suspicious patterns
        self.suspicious_patterns = {
            'generic_greeting': r'(dear (customer|user|valued|account holder|member)|hello (user|customer)|to whom it may concern)',
            'password_request': r'(password|login|credentials|account.*verif|verify.*account|security.*update)',
            'financial_urgent': r'(bank.*account|payment.*due|invoice.*pending|bill.*overdue|refund.*claim)',
            'suspicious_link': r'(https?://[^\s]*\.(xyz|tk|ml|ga|cf|gq|pw|cc|loan|click|bid|review|download)[^\s]*)',
            'free_offer': r'(free.*gift|free.*money|free.*trial|no.*cost|no.*fee|100%.*free)',
            'winning_announcement': r'(winner|won.*prize|congratulation|selected|you.*won|lucky.*winner)'
        }

    def load_spam_wordlist(self, path):
        """Load spam wordlist from file"""
        spam_words = []
        try:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        # Clean the word
                        word = re.sub(r'[^\w\s]', '', line.lower())
                        if word and len(word) > 2:  # Only add words longer than 2 characters
                            spam_words.append(word)
            print(f"✓ Loaded {len(spam_words)} spam words from {path}")
        except FileNotFoundError:
            print(f"⚠️ Warning: Spam wordlist not found at {path}")
            spam_words = [
                'urgent', 'free', 'winner', 'congratulations', 'click', 'verify',
                'password', 'account', 'suspended', 'locked', 'money', 'cash',
                'prize', 'won', 'selected', 'offer', 'limited', 'time', 'now',
                'immediately', 'asap', 'security', 'update', 'confirm', 'dear'
            ]
            print(f"✓ Using default spam wordlist with {len(spam_words)} words")

        return spam_words

    def preprocess_text(self, text):
        """Preprocess text for analysis"""
        if not text:
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove special characters but keep basic punctuation for sentiment
        text = re.sub(r'[^\w\s.!?]', ' ', text)

        # Tokenize
        tokens = word_tokenize(text)

        # Remove stopwords and short words
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]

        # Stem words
        tokens = [self.stemmer.stem(word) for word in tokens]

        return ' '.join(tokens)

    def extract_features(self, email_text):
        """Extract features from email text"""
        features = {}

        # Basic statistics
        features['length'] = len(email_text)
        features['word_count'] = len(email_text.split())

        # Spam word analysis
        text_lower = email_text.lower()
        found_spam_words = []

        for spam_word in self.spam_words:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(spam_word) + r'\b'
            if re.search(pattern, text_lower):
                found_spam_words.append(spam_word)

        features['spam_word_matches'] = len(found_spam_words)
        features['found_spam_words'] = found_spam_words

        # Urgency analysis
        urgency_count = 0
        for keyword in self.urgency_keywords:
            if keyword in text_lower:
                urgency_count += 1

        features['urgent_keywords'] = urgency_count

        # Pattern detection
        for pattern_name, pattern in self.suspicious_patterns.items():
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            features[f'pattern_{pattern_name}'] = len(matches)

        # Structural features
        features['all_caps_words'] = len(re.findall(r'\b[A-Z]{3,}\b', email_text))
        features['exclamation_marks'] = email_text.count('!')
        features['question_marks'] = email_text.count('?')
        features['dollar_signs'] = email_text.count('$')

        # Link analysis
        links = re.findall(r'https?://\S+', email_text)
        features['has_links'] = 1 if links else 0
        features['link_count'] = len(links)

        # HTML analysis
        features['has_html'] = 1 if ('<html>' in text_lower or '<body>' in text_lower) else 0

        # Sentiment analysis
        sentiment = self.sia.polarity_scores(email_text)
        features['sentiment_neg'] = sentiment['neg']
        features['sentiment_neu'] = sentiment['neu']
        features['sentiment_pos'] = sentiment['pos']
        features['sentiment_compound'] = sentiment['compound']

        # Email structure
        lines = email_text.split('\n')
        features['line_count'] = len(lines)
        features['avg_line_length'] = np.mean([len(line) for line in lines]) if lines else 0

        return features

    def calculate_phishing_score(self, features):
        """Calculate phishing probability score"""
        score = 0
        max_score = 100

        # Spam words contribute up to 40 points
        spam_score = min(features['spam_word_matches'] * 2, 40)
        score += spam_score

        # Urgency contributes up to 20 points
        urgency_score = min(features['urgent_keywords'] * 3, 20)
        score += urgency_score

        # Structural features
        if features['all_caps_words'] > 5:
            score += min(features['all_caps_words'], 10)

        if features['exclamation_marks'] > 3:
            score += min(features['exclamation_marks'], 10)

        # Links
        if features['has_links']:
            score += 10

        # Suspicious patterns
        pattern_score = sum([features.get(f'pattern_{p}', 0) * 2 for p in self.suspicious_patterns.keys()])
        score += min(pattern_score, 20)

        # Sentiment (negative emails are more suspicious)
        if features['sentiment_compound'] < -0.5:
            score += 10

        # Normalize score to probability (0-1)
        probability = min(score / max_score, 0.95)

        return probability

    def analyze_email(self, email_text):
        """Main analysis function"""
        if not email_text or len(email_text.strip()) == 0:
            return {
                'is_phishing': False,
                'probability': 0,
                'features': {},
                'reasoning': ['Empty email text']
            }

        # Extract features
        features = self.extract_features(email_text)

        # Calculate probability
        probability = self.calculate_phishing_score(features)

        # Determine if phishing
        is_phishing = probability > 0.5

        # Generate reasoning
        reasoning = []

        if features['spam_word_matches'] > 5:
            reasoning.append(f"Contains {features['spam_word_matches']} spam indicator words")

        if features['urgent_keywords'] > 2:
            reasoning.append(f"Uses {features['urgent_keywords']} urgent/pressure keywords")

        if features['all_caps_words'] > 3:
            reasoning.append(f"Has {features['all_caps_words']} ALL-CAPS words (common in spam)")

        if features['exclamation_marks'] > 5:
            reasoning.append(f"Uses {features['exclamation_marks']} exclamation marks")

        if features['has_links']:
            reasoning.append("Contains clickable links (common in phishing)")

        # If no specific reasoning, provide general assessment
        if not reasoning:
            if probability > 0.7:
                reasoning.append("High probability based on multiple factors")
            elif probability > 0.4:
                reasoning.append("Moderate suspicion level")
            else:
                reasoning.append("Appears normal based on current analysis")

        return {
            'is_phishing': is_phishing,
            'probability': probability,
            'features': features,
            'reasoning': reasoning
        }

    def generate_wordcloud(self, email_text, save_path=None):
        """Generate word cloud from email text"""
        if not email_text:
            return None

        # Preprocess text
        processed_text = self.preprocess_text(email_text)

        if not processed_text:
            return None

        # Generate word cloud
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            max_words=100,
            contour_width=3,
            contour_color='steelblue'
        ).generate(processed_text)

        # Plot
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Email Word Cloud', fontsize=16, pad=20)

        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)

        return plt

    def get_detailed_report(self, email_text):
        """Generate detailed analysis report"""
        analysis = self.analyze_email(email_text)

        report = {
            'summary': {
                'is_phishing': analysis['is_phishing'],
                'confidence': analysis['probability'],
                'risk_level': self.get_risk_level(analysis['probability'])
            },
            'features': analysis['features'],
            'recommendations': self.get_recommendations(analysis),
            'statistics': {
                'total_words': analysis['features'].get('word_count', 0),
                'unique_spam_words': len(analysis['features'].get('found_spam_words', [])),
                'suspicious_patterns': sum([1 for k in analysis['features'].keys()
                                            if k.startswith('pattern_') and analysis['features'][k] > 0])
            }
        }

        return report

    def get_risk_level(self, probability):
        """Get risk level based on probability"""
        if probability >= 0.8:
            return "CRITICAL"
        elif probability >= 0.6:
            return "HIGH"
        elif probability >= 0.4:
            return "MEDIUM"
        elif probability >= 0.2:
            return "LOW"
        else:
            return "VERY LOW"

    def get_recommendations(self, analysis):
        """Get recommendations based on analysis"""
        recommendations = []

        if analysis['is_phishing']:
            recommendations.append("DO NOT click any links in this email")
            recommendations.append("DO NOT download any attachments")
            recommendations.append("Report this email as phishing to your provider")
            recommendations.append("Delete the email immediately")
            recommendations.append("If you've interacted, change your passwords")
        else:
            recommendations.append("Email appears safe, but remain cautious")
            recommendations.append("Verify sender email address")
            recommendations.append("Hover over links before clicking")
            recommendations.append("Be cautious with unexpected attachments")

        return recommendations


# Test function
def test_processor():
    """Test the email processor"""
    processor = EmailProcessor("spam_wordlist.txt")

    # Test email
    test_email = """Dear Customer,

URGENT: Your account has been suspended due to suspicious activity!

To reactivate your account, please CLICK HERE NOW: http://fake-bank-verify.xyz

This is your FINAL WARNING! Your account will be PERMANENTLY DELETED in 24 hours!

Best regards,
Security Team
Your Bank"""

    result = processor.analyze_email(test_email)
    print("Test Results:")
    print(f"Is Phishing: {result['is_phishing']}")
    print(f"Probability: {result['probability']:.1%}")
    print(f"Spam Words Found: {result['features'].get('spam_word_matches', 0)}")
    print(f"Reasoning: {', '.join(result['reasoning'])}")

    return result


if __name__ == "__main__":
    test_processor()
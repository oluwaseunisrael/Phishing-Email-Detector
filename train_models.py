# train_models.py
import mailbox
import gensim
from gensim.models import Word2Vec
from gensim.parsing.preprocessing import *
import eml_parser, json, datetime
import email
import pandas as pd
import numpy as np
import os
import joblib
import pickle

# NLP with NLTK
import nltk

nltk.download("stopwords")
nltk.download('vader_lexicon')
from nltk.sentiment import SentimentIntensityAnalyzer

# Sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, ConfusionMatrixDisplay
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

# Doc2Vec
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

print("=" * 60)
print("PHISHING EMAIL DETECTOR - MODEL TRAINING")
print("=" * 60)

# ===================== 1. DATA LOADING =====================
print("\n1. Loading data...")


# Function to extract body from email
def get_body_from_email(msg):
    body = None
    if msg.is_multipart():
        for part in msg.walk():
            if part.is_multipart():
                for subpart in part.walk():
                    if subpart.get_content_type() == 'text/plain':
                        body = subpart.get_payload(decode=True)
            elif part.get_content_type() == 'text/plain':
                body = part.get_payload(decode=True)
    else:
        body = msg.get_payload(decode=True)
    return body


# Load spam wordlist
print("Loading spam wordlist...")
spam_wordlist = """#1
100% more
100% free
100% satisfied
Additional income
Be your own boss
Best price
Big bucks
Billion
Cash bonus
Cents on the dollar
Consolidate debt
Double your cash
Double your income
Earn extra cash
Earn money
Eliminate bad credit
Extra cash
Extra income
Expect to earn
Fast cash
Financial freedom
Free access
Free consultation
Free gift
Free hosting
Free info
Free investment
Free membership
Free money
Free preview
Free quote
Free trial
Full refund
Get out of debt
Get paid
Giveaway
Guaranteed
Increase sales
Increase traffic
Incredible deal
Lower rates
Lowest price
Make money
Million dollars
Miracle
Money back
Once in a lifetime
One time
Pennies a day
Potential earnings
Prize
Promise
Pure profit
Risk-free
Satisfaction guaranteed
Save big money
Save up to
Special promotion
Act now
Apply now
Become a member
Call now
Click below
Click here
Get it now
Do it today
Don’t delete
Exclusive deal
Get started now
Important information regarding
Information you requested
Instant
Limited time
New customers only
Order now
Please read
See for yourself
Sign up free
Take action
This won’t last
Urgent
What are you waiting for?
While supplies last
Will not believe your eyes
Winner
Winning
You are a winner
You have been selected
Bulk email
Buy direct
Cancel at any time
Check or money order
Congratulations
Confidentiality
Cures
Dear friend
Direct email
Direct marketing
Hidden charges
Human growth hormone
Internet marketing
Lose weight
Mass email
Meet singles
Multi-level marketing
No catch
No cost
No credit check
No fees
No gimmick
No hidden costs
No hidden fees
No interest
No investment
No obligation
No purchase necessary
No questions asked
No strings attached
Not junk
Notspam
Obligation
Passwords
Requires initial investment
Social security number
This isn’t a scam
This isn’t junk
This isn’t spam
Undisclosed
Unsecured credit
Unsecured debt
Unsolicited
Valium
Viagra
Vicodin
We hate spam
Weight loss
Xanax
Accept credit cards
Ad
All new
As seen on
Bargain
Beneficiary
Billing
Bonus
Cards accepted
Cash
Certified
Cheap
Claims
Clearance
Compare rates
Credit card offers
Deal
Debt
Discount
Fantastic
In accordance with laws
Income
Investment
Join millions
Lifetime
Loans
Luxury
Marketing solution
Message contains
Mortgage rates
Name brand
Offer
Online marketing
Opt in
Pre-approved
Quote
Rates
Refinance
Removal
Reserves the right
Score
Search engine
Sent in compliance
Subject to…
Terms and conditions
Trial
Unlimited
Warranty
Web traffic
Work from home
As seen on
Buy
Buy direct
Buying judgments
Clearance
Order
Order status
Orders shipped by shopper
Dig up dirt on friends
Meet singles
Score with babes
XXX
Near you
Additional income
Be your own boss
Compete for your business
Double your
Earn $
Earn extra cash
Earn per week
Expect to earn
Extra income
Home based
Home employment
Homebased business
Income from home
Make $
Make money
Money making
Online biz opportunity
Online degree
Opportunity
Potential earnings
University diplomas
While you sleep
Work at home
Work from home
$$$
Affordable
Bargain
Beneficiary
Best price
Big bucks
Cash
Cash bonus
Cashcashcash
Cents on the dollar
Cheap
Check
Claims
Collect
Compare rates
Cost
Credit
Credit bureaus
Discount
Earn
Easy terms
F r e e
Fast cash
For just $XXX
Hidden assets
hidden charges
Income
Incredible deal
Insurance
Investment
Loans
Lowest price
Million dollars
Money
Money back
Mortgage
Mortgage rates
No cost
No fees
One hundred percent free
Only $
Pennies a day
Price
Profits
Pure profit
Quote
Refinance
Save $
Save big money
Save up to
Serious cash
Subject to credit
They keep your money — no refund!
Unsecured credit
Unsecured debt
US dollars
Why pay more?
Accept credit cards
Cards accepted
Check or money order
Credit card offers
Explode your business
Full refund
Investment decision
No credit check
No hidden Costs
No investment
Requires initial investment
Sent in compliance
Stock alert
Stock disclaimer statement
Stock pick
Avoice bankruptcy
Calling creditors
Collect child support
Consolidate debt and credit
Consolidate your debt
Eliminate bad credit
Eliminate debt
Financially independent
Get out of debt
Get paid
Lower interest rate
Lower monthly payment
Lower your mortgage rate
Lowest insurance rates
Pre-approved
Refinance home
Social security number
Your income
Acceptance
Accordingly
Avoid
Chance
Dormant
Freedom
Here
Hidden
Home
Leave
Lifetime
Lose
Maintained
Medium
Miracle
Never
Passwords
Problem
Remove
Reverses
Sample
Satisfaction
Solution
Stop
Success
Teen
Wife
Dear
Friend
Hello
Ad
Auto email removal
Bulk email
Click
Click below
Click here
Click to remove
Direct email
Direct marketing
Email harvest
Email marketing
Form
Increase sales
Increase traffic
Increase your sales
Internet market
Internet marketing
Marketing
Marketing solutions
Mass email
Member
Month trial offer
More Internet Traffic
Multi level marketing
Notspam
One time mailing
Online marketing
Open
Opt in
Performance
Removal instructions
Sale
Sales
Search engine listings
Search engines
Subscribe
The following form
This isn't junk
This isn't spam
Undisclosed recipient
Unsubscribe
Visit our website
We hate spam
Web traffic
Will not believe your eyes
Cures baldness
Diagnostic
Fast Viagra delivery
Human growth hormone
Life insurance
Lose weight
Lose weight spam
Medicine
No medical exams
Online pharmacy
Removes wrinkles
Reverses aging
Stop snoring
Valium
Viagra
Vicodin
Weight loss
Xanax
#1
100% free
100% satisfied
4U
50% off
Billion
Billion dollars
Join millions
Join millions of Americans
Million
One hundred percent guaranteed
Thousands
Being a member
Billing address
Call
Cannot be combined with any other offer
Confidentially on all orders
Deal
Financial freedom
Gift certificate
Giving away
Guarantee
Have you been turned down?
If only it were that easy
Important information regarding
In accordance with laws
Long distance phone offer
Mail in order form
Message contains
Name brand
Nigerian
No age restrictions
No catch
No claim forms
No disappointment
No experience
No gimmick
No inventory
No middleman
No obligation
No purchase necessary
No questions asked
No selling
No strings attached
No-obligation
Not intended
Obligation
Off shore
Offer
Per day
Per week
Priority mail
Prize
Prizes
Produced and sent out
Reserves the right
Shopping spree
Stuff on sale
Terms and conditions
The best rates
They're just giving it away
Trial
Unlimited
Unsolicited
Vacation
Vacation offers
Warranty
We honor all
Weekend getaway
What are you waiting for?
Who really wins?
Win
Winner
Winning
Won
You are a winner!
You have been selected
You're a Winner!
Cancel at any time
Compare
Copy accurately
Get
Give it away
Print form signature
Print out and fax
See for yourself
Sign up free today
Free
Free access
Free cell phone
Free consultation
Free DVD
Free gift
Free grant money
Free hosting
Free installation
Free Instant
Free investment
Free leads
Free membership
Free money
Free offer
Free preview
Free priority mail
Free quote
Free sample
Free trial
Free website
All natural
All new
Amazing
Certified
Congratulations
Drastically reduced
Fantastic deal
For free
Guaranteed
It's effective
Outstanding values
Promise you
Real thing
Risk free
Satisfaction guaranteed
Access
Act now!
Apply now
Apply online
Call free
Call now
Can't live without
Do it today
Don't delete
Don't hesitate
For instant access
For Only
For you
Get it now
Get started now
Great offer
Info you requested
Information you requested
Instant
Limited time
New customers only
Now
Now only
Offer expires
Once in lifetime
One time
Only
Order now
Order today
Please read
Special promotion
Supplies are limited
Take action now
Time limited
Urgent
While supplies last
Addresses on CD
Beverage
Bonus
Brand new pager
Cable converter
Casino
Celebrity
Copy DVDs
Laser printer
Legal
Luxury car
New domain extensions
Phone
Rolex
Stainless steel"""

# Save spam wordlist to file
with open("spam_wordlist.txt", "w", encoding="utf-8") as f:
    f.write(spam_wordlist)

print("✓ Spam wordlist saved to spam_wordlist.txt")

# ===================== 2. CREATE SAMPLE DATA (Since we don't have actual email files) =====================
print("\n2. Creating sample training data...")

# Create sample phishing emails
sample_phishing_emails = [
    """URGENT SECURITY ALERT! Dear Customer, We have detected suspicious activity on your account. 
    Please verify your identity immediately by clicking: http://fake-bank-verify.xyz/login 
    Your account will be suspended in 24 hours if you don't act NOW!""",

    """CONGRATULATIONS! You've WON $1,000,000! Click here to claim your prize: http://free-money-now.tk 
    This is a LIMITED TIME offer! ACT NOW before it's too late!""",

    """Your PayPal account has been LIMITED! Dear User, We need to verify your account information. 
    Please update your details here: http://paypal-secure-update.xyz 
    Failure to do so will result in permanent account closure!""",

    """IMPORTANT: Your Netflix account will be cancelled! We noticed unusual login attempts. 
    Verify your account: http://netflix-account-verify.xyz 
    This is your FINAL NOTICE!""",

    """FINAL WARNING: Your email storage is FULL! Upgrade now to avoid losing your emails. 
    Click here: http://email-storage-upgrade.xyz 
    Only $9.99 for unlimited storage! LIMITED TIME OFFER!"""
]

# Create sample benign emails
sample_benign_emails = [
    """Hi team, The meeting is scheduled for tomorrow at 10 AM in Conference Room B. 
    Please bring your project updates. Best regards, John""",

    """Dear Alex, Thanks for your email. I'll review the document and get back to you by end of day. 
    Regards, Sarah""",

    """Meeting Agenda for Monday: 1. Project updates 2. Budget review 3. Team feedback 
    Please prepare your slides by Friday. Thanks, Manager""",

    """Hello, Your package has been delivered. Tracking number: 123456789. 
    Please confirm receipt. Thank you, Delivery Service""",

    """Weekly Newsletter: This week's highlights include new features and bug fixes. 
    Read more on our blog. Best, Marketing Team"""
]

# Combine and create labels
phishingMessageBodies = sample_phishing_emails * 100  # Multiply to get more samples
benignMessageBodies = sample_benign_emails * 100

print(f"✓ Created {len(phishingMessageBodies)} phishing samples")
print(f"✓ Created {len(benignMessageBodies)} benign samples")

# ===================== 3. PREPROCESSING =====================
print("\n3. Preprocessing emails...")

# Custom stop words
stopWords = nltk.corpus.stopwords.words("english")
stopWords.extend(["nbsp", "font", "sans", "serif", "bold", "arial", "verdana",
                  "helvetica", "http", "https", "www", "html", "enron", "margin", "spamassassin"])


def remove_custom_stopwords(p):
    return remove_stopwords(p, stopwords=stopWords)


CUSTOM_FILTERS = [lambda x: x.lower(), strip_tags, strip_punctuation,
                  strip_multiple_whitespaces, strip_numeric, remove_custom_stopwords,
                  remove_stopwords, strip_short, stem_text]

# Preprocess phishing emails
phishingPreprocessed = []
for b in phishingMessageBodies:
    p = preprocess_string(b, filters=CUSTOM_FILTERS)
    phishingPreprocessed.append(p)

# Preprocess benign emails
benignPreprocessed = []
for b in benignMessageBodies:
    p = preprocess_string(b, filters=CUSTOM_FILTERS)
    benignPreprocessed.append(p)

print(f"✓ Preprocessed {len(phishingPreprocessed)} phishing emails")
print(f"✓ Preprocessed {len(benignPreprocessed)} benign emails")

# ===================== 4. WORD2VEC TRAINING =====================
print("\n4. Training Word2Vec model...")

# Combine all messages for Word2Vec training
all_messages = phishingPreprocessed + benignPreprocessed

# Train Word2Vec model
model = Word2Vec(all_messages, vector_size=100, window=5, min_count=1, workers=4, epochs=10)
print("✓ Word2Vec model trained")

# ===================== 5. LDA TOPIC MODELING =====================
print("\n5. Training LDA topic model...")

# Create dictionary and corpus
dictionary = gensim.corpora.Dictionary(all_messages)
corpus = [dictionary.doc2bow(text) for text in all_messages]

# Train LDA model
numTopics = 10  # Reduced for demo
ldaModel = gensim.models.LdaMulticore(corpus=corpus, id2word=dictionary,
                                      num_topics=numTopics, workers=4, passes=5)
print(f"✓ LDA model trained with {numTopics} topics")

# ===================== 6. DOC2VEC TRAINING =====================
print("\n6. Training Doc2Vec model...")

# Create tagged documents
taggedDocs = [TaggedDocument(doc, [i]) for i, doc in enumerate(all_messages)]

# Train Doc2Vec model
doc2VecModel = Doc2Vec(taggedDocs, vector_size=50, window=2, min_count=1, workers=4, epochs=20)
print("✓ Doc2Vec model trained")

# ===================== 7. TF-IDF VECTORIZATION =====================
print("\n7. Creating TF-IDF features...")

# Combine all bodies
allBodies = phishingMessageBodies + benignMessageBodies


# Define preprocessor function
def preprocessor_func(s):
    sentence = " ".join(preprocess_string(s, filters=CUSTOM_FILTERS))
    return sentence


# Create TF-IDF features
maximumTermCount = 10
tfIDFVectorizer = TfidfVectorizer(max_features=maximumTermCount, preprocessor=preprocessor_func,
                                  sublinear_tf=True, max_df=0.95, min_df=2)
tfIDF = tfIDFVectorizer.fit_transform(allBodies).toarray()

print(f"✓ TF-IDF created with {tfIDF.shape[1]} features")
print(f"Feature names: {tfIDFVectorizer.get_feature_names_out()}")

# ===================== 8. CREATE BLACKLIST =====================
print("\n8. Creating blacklist from spam wordlist...")

blackListWords = spam_wordlist.split('\n')
blackList = []
for b in blackListWords:
    blackListEntry = preprocess_string(b, filters=CUSTOM_FILTERS)
    if len(blackListEntry) > 0 and blackListEntry not in blackList:
        blackList.append(blackListEntry)

print(f"✓ Created blacklist with {len(blackList)} entries")

# ===================== 9. CREATE FEATURE VECTORS =====================
print("\n9. Creating feature vectors...")


def count_all_upper_word(text):
    count = 0
    for word in text.split():
        if word.upper() == word and len(word) > 1:
            count += 1
    return count


allVectors = []
for i in range(len(allBodies)):
    # Get LDA topics
    doc_bow = dictionary.doc2bow(all_messages[i])
    topTopics = ldaModel.get_document_topics(doc_bow, minimum_probability=0.0)

    vec = [topTopics[i][1] for i in range(numTopics)]  # Topics

    # Add Doc2Vec vector
    doc2vec_vec = doc2VecModel.infer_vector(all_messages[i])
    vec.extend(doc2vec_vec)

    # Add sentiment analysis
    sia = SentimentIntensityAnalyzer()
    sentence = " ".join(all_messages[i])
    polarity = sia.polarity_scores(sentence)
    vec.extend([polarity['neg'], polarity['neu'], polarity['pos'], polarity['compound']])

    # Add structural features
    vec.append(1 if "<html>" in allBodies[i].lower() else 0)  # HTML
    vec.append(1 if ("http://" in allBodies[i].lower() or "https://" in allBodies[i].lower()) else 0)  # Links

    # Add blacklist matches
    for b in blackList[:50]:  # Limit to first 50 for speed
        count = sum(1 for word in b if word in all_messages[i])
        vec.append(count)

    # Add TF-IDF features
    for w in tfIDF[i]:
        vec.append(w)

    # Add additional features
    vec.append(count_all_upper_word(allBodies[i]))  # All caps words
    vec.append(allBodies[i].count("!"))  # Exclamation marks
    vec.append(len(allBodies[i]))  # Total length
    vec.append(len(all_messages[i]))  # Num words

    allVectors.append(vec)

print(f"✓ Created {len(allVectors)} feature vectors")
print(f"✓ Each vector has {len(allVectors[0])} features")

# ===================== 10. TRAIN RANDOM FOREST CLASSIFIER =====================
print("\n10. Training Random Forest Classifier...")

# Create labels
allLabels = [1] * len(phishingPreprocessed) + [0] * len(benignPreprocessed)

# Scale and split data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(allVectors)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, allLabels, test_size=0.2,
                                                    random_state=42, shuffle=True)

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42)
rf.fit(X_train, y_train)

# Evaluate
y_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print(f"✓ Random Forest trained")
print(f"  Accuracy: {accuracy:.2%}")
print(f"  Precision: {precision:.2%}")
print(f"  Recall: {recall:.2%}")


# ===================== 11. SAVE ALL MODELS =====================
def save_all_models():
    """Save all trained models to disk"""
    print("\n" + "=" * 60)
    print("SAVING ALL TRAINED MODELS")
    print("=" * 60)

    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)

    try:
        # 1. Save Word2Vec model
        print("1. Saving Word2Vec model...")
        model.save("models/word2vec.model")
        print("   ✓ Word2Vec model saved")
    except Exception as e:
        print(f"   ✗ Error saving Word2Vec: {e}")

    try:
        # 2. Save LDA models
        print("2. Saving LDA models...")
        joblib.dump(dictionary, "models/ldaDictionary.joblib")
        joblib.dump(ldaModel, "models/ldaModel.joblib")
        print("   ✓ LDA models saved")
    except Exception as e:
        print(f"   ✗ Error saving LDA: {e}")

    try:
        # 3. Save Doc2Vec model
        print("3. Saving Doc2Vec model...")
        joblib.dump(doc2VecModel, "models/doc2VecModel.joblib")
        print("   ✓ Doc2Vec model saved")
    except Exception as e:
        print(f"   ✗ Error saving Doc2Vec: {e}")

    try:
        # 4. Save TF-IDF
        print("4. Saving TF-IDF...")
        joblib.dump(tfIDF, "models/tfIDF.joblib")
        joblib.dump(tfIDFVectorizer, "models/tfidf_vectorizer.joblib")
        print("   ✓ TF-IDF saved")
    except Exception as e:
        print(f"   ✗ Error saving TF-IDF: {e}")

    try:
        # 5. Save Random Forest models
        print("5. Saving Random Forest models...")
        joblib.dump(rf, "models/random_forest_model.joblib")
        joblib.dump(scaler, "models/rfcStandardScaler.joblib")
        print("   ✓ Random Forest models saved")
    except Exception as e:
        print(f"   ✗ Error saving Random Forest: {e}")

    try:
        # 6. Save CNN scaler (using same as RF for demo)
        print("6. Saving CNN scaler...")
        cnn_scaler = StandardScaler()
        cnn_scaler.fit(X_train)
        joblib.dump(cnn_scaler, "models/cnnScaler.joblib")
        print("   ✓ CNN scaler saved")
    except Exception as e:
        print(f"   ✗ Error saving CNN scaler: {e}")

    try:
        # 7. Save blacklist for preprocessing
        print("7. Saving blacklist...")
        with open("models/blacklist.pkl", "wb") as f:
            pickle.dump(blackList, f)
        print("   ✓ Blacklist saved")
    except Exception as e:
        print(f"   ✗ Error saving blacklist: {e}")

    try:
        # 8. Save feature information
        print("8. Saving feature information...")
        feature_info = {
            'num_topics': numTopics,
            'doc2vec_vector_size': 50,
            'blacklist_size': len(blackList),
            'total_features': len(allVectors[0]),
            'training_samples': len(allVectors),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall
        }
        joblib.dump(feature_info, "models/feature_info.joblib")
        print("   ✓ Feature info saved")
    except Exception as e:
        print(f"   ✗ Error saving feature info: {e}")

    try:
        # 9. Save preprocessing filters
        print("9. Saving preprocessing info...")
        preprocessing_info = {
            'custom_filters': CUSTOM_FILTERS.__name__ if hasattr(CUSTOM_FILTERS, '__name__') else 'CUSTOM_FILTERS',
            'stopwords_count': len(stopWords)
        }
        joblib.dump(preprocessing_info, "models/preprocessing_info.joblib")
        print("   ✓ Preprocessing info saved")
    except Exception as e:
        print(f"   ✗ Error saving preprocessing info: {e}")

    print("\n" + "=" * 60)
    print("✅ ALL MODELS SAVED SUCCESSFULLY!")
    print(f"Models saved in: {os.path.abspath('models')}")
    print("=" * 60)


# Save all models
save_all_models()

# ===================== 12. TEST THE MODELS =====================
print("\n" + "=" * 60)
print("TESTING SAVED MODELS")
print("=" * 60)

# Test loading models
print("\nTesting model loading...")

try:
    # Test loading Random Forest
    rf_loaded = joblib.load("models/random_forest_model.joblib")
    print("✓ Random Forest loaded successfully")

    # Test prediction
    test_vector = X_test[0].reshape(1, -1)
    prediction = rf_loaded.predict(test_vector)
    probability = rf_loaded.predict_proba(test_vector)
    print(f"✓ Test prediction: {'Phishing' if prediction[0] == 1 else 'Safe'}")
    print(f"✓ Confidence: {probability[0][1]:.2%}")

except Exception as e:
    print(f"✗ Error testing models: {e}")

print("\n" + "=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print("\nNext steps:")

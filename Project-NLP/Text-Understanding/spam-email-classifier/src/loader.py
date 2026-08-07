"""
Data loader for Spam Email Classification.
Loads the spam email dataset or generates synthetic data.
"""

import os


SYNTHETIC_SPAM = [
    "URGENT! You have won a free iPhone 15! Click here immediately to claim your prize. Limited time offer, act now!",
    "Congratulations! Your email address has been selected as the winner of our lottery. Send us your bank details to receive your million-dollar prize.",
    "Get cheap prescription drugs online without a prescription. No doctor visit needed. Discreet shipping worldwide.",
    "Make money from home! Work just 2 hours a day and earn $5000 weekly. This is not a scam. Visit our website for details.",
    "Hot single women in your area want to meet you! Click here to see profiles now. 100% free to join.",
    "Your PayPal account has been compromised! Verify your identity immediately by clicking this link to avoid account suspension.",
    "Earn $200 per day working from home with no experience required. This opportunity is closing soon. Apply now!",
    "You have an unclaimed inheritance of $5 million from a distant relative. Contact us to process your claim immediately.",
    "Buy cheap followers and likes for Instagram, Twitter, and TikTok. Get 10000 followers for just $19.99.",
    "FREE MONEY! Click this link to get a $1000 Amazon gift card. Survey takes only 2 minutes to complete.",
    "Your computer may be infected with a virus! Download our free antivirus software now to protect your system.",
    "Invest in cryptocurrency and double your money in 48 hours. Limited spots available for our exclusive trading group.",
    "Congratulations Amazon customer! You have been selected for a free $100 gift card. Claim within 24 hours.",
    "Weight loss miracle pill! Lose 30 pounds in 30 days without diet or exercise. Read what celebrities are saying.",
    "Your car warranty has expired! Act now to renew at a low price. Call this number immediately to avoid penalties.",
    "Nigerian prince needs your help transferring $50 million out of the country. You will receive 30% commission.",
    "Exclusive investment opportunity with 200% returns in 90 days. Do not miss this once-in-a-lifetime offer.",
    "Your Netflix account has been suspended. Update your payment information by clicking this link immediately.",
    "Dating site for married people. Meet someone discreet in your area tonight. No strings attached.",
    "Enlarge your penis naturally with our proven herbal supplement. Results in 30 days or your money back.",
    "Dear friend, I am writing to you from a prison cell. I need your help to transfer my inheritance of $10 million.",
    "FREE Download: Latest movies, music, and software. No registration required. Download millions of files now.",
    "Your Microsoft Windows license has expired. Update now to avoid losing your files and data permanently.",
    "Billion-dollar startup is giving away free stock. Sign up today and receive $500 in free shares.",
    "Credit card debt relief program. Reduce your payments by 70%. Stop collection calls immediately.",
    "Exclusive insider stock tips that made our members millions. Join our private trading club for just $99/month.",
    "Congratulations! You have been pre-approved for a $50,000 loan. No credit check required. Apply now.",
    "Your package delivery notification: A package from UPS could not be delivered. Click here to reschedule.",
    "Online pharmacy selling all prescription drugs at 80% off retail prices. No prescription needed.",
    "Work as a mystery shopper and earn $500 per assignment. Flexible hours, free products, and great pay.",
    "Your social security number has been used in fraudulent activity. Call this number immediately to verify your identity.",
    "Amazing business opportunity in cryptocurrency mining. Guaranteed daily returns of 5% for the next 5 years.",
    "You have been randomly selected for a free vacation to Hawaii. Pay only a small processing fee to confirm.",
    "New weight loss breakthrough! Doctors are shocked by this simple trick that melts 10 pounds per week.",
    "Your Apple ID has been locked for security reasons. Verify your account information to restore access.",
    "Multi-level marketing opportunity: Join our team and become a millionaire in just 2 years. Zero risk.",
    "FREE iPad giveaway. Complete one quick survey and enter your shipping information to receive your free tablet.",
    "Debt consolidation loan at 0% interest. Consolidate all your debts into one easy monthly payment.",
    "Your car insurance quote is ready. Click here to see your personalized quote and save up to $1000 per year.",
    "High-paying work from home data entry job. Earn $800 per week processing simple online forms.",
    "Your online banking session has expired. Log in immediately to prevent unauthorized access to your account.",
    "Amazing opportunity to invest in offshore oil wells. Minimum investment $5000 with guaranteed returns of 300%.",
    "Free credit score check. See your credit score instantly without affecting your credit rating.",
    "Bitcoin mining software generates $1000 per day automatically. Download free and start earning now.",
    "Congratulations! You have won a Samsung Galaxy phone in our online sweepstakes. Claim your prize now.",
    "Your USPS package is waiting. A small customs fee must be paid before it can be delivered to you.",
    "Private message from someone who shares your interests. Click here to read your message immediately.",
    "Medical alert: A recall has been issued for your medication. Click here to see if you are affected.",
    "Earning $10,000 per month from home is easier than you think. Read our success stories and testimonials.",
    "Your lottery ticket has matched the winning numbers! Prize amount: $2.5 million. Contact us to claim.",
    "Discount luxury goods: Rolex, Gucci, and Prada at 90% off. Limited stock available. Order now!",
]


SYNTHETIC_HAM = [
    "Hi Team, Please find attached the quarterly financial report for your review. Let me know if you have any questions.",
    "Hi John, Thanks for the meeting yesterday. I have sent over the contract for your signature as discussed.",
    "Dear Valued Customer, Your order has been shipped and should arrive within 3-5 business days. Tracking number: 1Z999AA1.",
    "Hi Sarah, Can we reschedule our call to Friday at 3pm? I have a conflict earlier that day.",
    "Reminder: Team meeting tomorrow at 10am in Conference Room B. Please bring your project updates.",
    "Hi, Your subscription has been renewed successfully. You will not be charged until next month.",
    "Dear Applicant, Thank you for your interest in the Software Engineer position. We would like to invite you for an interview.",
    "Hi Mom, Just wanted to let you know I arrived safely. Love and miss you. Call you this weekend.",
    "Hi, Please review the attached document and send me your feedback by end of day tomorrow. Thanks!",
    "Dear Customer, Your bank statement for the month of October is now available in your online account.",
    "Hi Team, Great job on the product launch! The initial feedback from customers has been overwhelmingly positive.",
    "Hi, I am writing to confirm our dinner reservation for Saturday at 7pm for a party of four.",
    "Dear Student, Your final exam schedule has been posted. Please check the portal for your specific date and time.",
    "Hi, The HR department will be closed on Friday for the company-wide holiday. Normal hours resume Monday.",
    "Thank you for your purchase! Your order confirmation number is ORD-12345. Estimated delivery: 5-7 business days.",
    "Hi David, I received your email and will get back to you with the details by tomorrow afternoon.",
    "Dear Patient, This is a reminder of your scheduled appointment on Wednesday at 2pm with Dr. Smith.",
    "Hi, Please approve the attached expense report for reimbursement. Let me know if you need any additional information.",
    "Dear Subscriber, You have successfully subscribed to our newsletter. You can manage your preferences anytime.",
    "Hi Team, The updated company policies have been posted to the intranet. Please review them at your earliest convenience.",
    "Hi, Thank you for registering for our webinar next Tuesday. The link and agenda will be sent 24 hours before.",
    "Dear Resident, Your lease renewal is due next month. Please contact our office to discuss your options.",
    "Hi, The server maintenance has been scheduled for Saturday from 2am to 6am. Please save your work before then.",
    "Dear Customer, Your feedback is very important to us. Please take a moment to complete our short survey.",
    "Hi Susan, Congrats on the promotion! We are all very proud of you and looking forward to celebrating.",
    "Hi, The quarterly sales figures have been updated in the shared drive. Let me know if you have questions.",
    "Dear Member, Your library books are due next week. Log in to your account to renew or check your borrowing history.",
    "Hi, Can you please send me the latest version of the presentation before the client meeting tomorrow?",
    "Dear Applicant, We have reviewed your application and would like to schedule a phone interview for next week.",
    "Hi Team, Lunch will be provided in the main conference room today for the all-hands meeting. See you there!",
    "Hi, Your flight has been confirmed for December 15th. Departure: 10:30am, Arrival: 2:45pm. Safe travels!",
    "Dear Valued Customer, We are excited to announce a new feature in our app. Update now to try it out.",
    "Hi Michael, Thanks for the birthday wishes! I really appreciate you remembering. Hope to see you soon.",
    "Hi, Please join us for the retirement celebration for Mr. Johnson this Friday at 4pm in the main hall.",
    "Dear Guest, Your hotel reservation for next week has been confirmed. Check-in time is 3pm. See you soon!",
    "Hi Team, The new parking guidelines are now in effect. Please move your vehicles to the designated areas.",
    "Dear Friend, I am writing to invite you to my daughter's graduation party next Saturday. Hope you can make it!",
    "Hi, The IT department will be upgrading our email system this weekend. Expect brief downtime on Saturday.",
    "Dear Colleague, Please welcome our new team member, Lisa, who will be joining us as a product manager.",
    "Hi, Your request for time off has been approved. Enjoy your vacation and we will see you on January 3rd.",
    "Dear Customer, We have received your support ticket and our team is working on resolving it. Ticket ID: #78901.",
    "Hi, I wanted to follow up on the proposal I sent last week. Let me know if you have any questions.",
    "Dear Member, Your gym membership renewal is coming up next month. Visit the front desk to update your payment.",
    "Hi, The company picnic has been scheduled for June 15th. RSVP by June 1st so we can plan accordingly.",
    "Dear Parent, Parent-teacher conferences are scheduled for next week. Please sign up for a time slot online.",
    "Hi, Thank you for your patience during the system outage yesterday. Everything is now back to normal.",
    "Dear Guest, We have updated our privacy policy. Please review the changes on our website at your convenience.",
    "Hi Team, Sales are up 25% this quarter. Great work everyone and keep up the excellent performance!",
    "Hi, The parking permit application deadline is approaching. Please submit your forms by Friday to avoid penalties.",
    "Dear Customer, We value your opinion. Please rate your recent experience with our customer service team.",
    "Hi Rachel, I just wanted to say thank you for helping me with the presentation. It went really well!",
    "Dear Constituent, Your request has been forwarded to the appropriate department. We will respond within 10 business days.",
]


def load_data(data_dir=None):
    """
    Load spam email classification data.
    Returns X (list of text), y (list of labels), feature_names.
    Falls back to synthetic data if no real dataset is found.
    """
    data_path = None
    if data_dir:
        candidates = [
            os.path.join(data_dir, "spam_email_dataset.csv"),
            os.path.join(data_dir, "spam.csv"),
            os.path.join(data_dir, "emails.csv"),
        ]
        for c in candidates:
            if os.path.exists(c):
                data_path = c
                break

    if data_path and os.path.exists(data_path):
        import pandas as pd
        df = pd.read_csv(data_path)
        text_col = None
        for col in df.columns:
            if 'text' in col.lower() or 'body' in col.lower() or 'message' in col.lower():
                text_col = col
                break
        if text_col is None:
            text_col = df.columns[0]
        label_col = None
        for col in df.columns:
            if 'label' in col.lower() or 'class' in col.lower() or 'spam' in col.lower():
                label_col = col
                break
        if label_col is None:
            label_col = df.columns[-1]

        X = df[text_col].tolist()
        y = df[label_col].tolist()
        return X, y, [text_col]

    # Synthetic fallback
    texts = []
    labels = []

    for text in SYNTHETIC_SPAM:
        texts.append(text)
        labels.append("spam")
    for text in SYNTHETIC_HAM:
        texts.append(text)
        labels.append("ham")

    # Augment with variations
    augmented = []
    aug_labels = []
    for t, l in zip(texts, labels):
        augmented.append(t)
        aug_labels.append(l)
        for phrase in ["Please review this:", "FYI:", " ", "..."]:
            augmented.append(f"{phrase} {t}" if phrase != " " else t)
            aug_labels.append(l)

    return augmented, aug_labels, ["text"]


if __name__ == "__main__":
    X, y, fn = load_data()
    print(f"Loaded {len(X)} samples")
    print(f"Labels: {list(set(y))}")

import csv
from pathlib import Path
from typing import List, Tuple

SAMPLE_EMAILS: List[Tuple[str, str]] = [
    # Phishing examples
    (
        "URGENT: Your bank account has been suspended! Click http://secure-bank-verify-login.com immediately to verify your password and PIN.",
        "Phishing",
    ),
    (
        "Security Alert: Unusual sign-in detected on your account. Confirm your identity within 24 hours at http://account-check-update.xyz or lose access.",
        "Phishing",
    ),
    (
        "Congratulations! You have won a $1,000 gift card reward. Claim now at http://free-rewards-claim.net and enter your card details.",
        "Phishing",
    ),
    (
        "Action Required: Your email mailbox quota is full. Re-authenticate your credentials immediately at http://mail-login-restore.com.",
        "Phishing",
    ),
    (
        "Final Notice: Unpaid invoice #8841 overdue. Download the urgent payment statement from http://billing-invoice-view.org today.",
        "Phishing",
    ),
    (
        "Verify your tax refund status now! Submit your personal details and bank account info at http://refund-portal-claim.com.",
        "Phishing",
    ),
    (
        "Password Expiration Notice: Your corporate password expires in 2 hours. Keep your current password by logging in at http://sso-reset-portal.com.",
        "Phishing",
    ),
    (
        "Delivery Failed: Package #TRK902 could not be delivered. Reschedule shipping and pay fee at http://parcel-redelivery-fee.com.",
        "Phishing",
    ),
    (
        "ALERT: Someone tried to reset your account security settings. Verify immediately at http://security-alert-confirm.net.",
        "Phishing",
    ),
    (
        "Limited Time Offer: Get 90% off software licenses today only! Click http://discount-software-deal.biz before offer expires.",
        "Phishing",
    ),
    # Safe (legitimate) examples
    (
        "Hi Nihal, sharing the notes from today's 5th semester study group. Let me know if you want to review the topics before tomorrow's class.",
        "Safe",
    ),
    (
        "Team meeting reminder: Our project sync is scheduled for Thursday at 4:00 PM in Lab 2. Please bring your progress updates.",
        "Safe",
    ),
    (
        "Your monthly electricity bill statement for November is available in your account dashboard. No action is needed if auto-pay is active.",
        "Safe",
    ),
    (
        "Thanks for attending the workshop today. Attached is the slide deck and reading list for your reference.",
        "Safe",
    ),
    (
        "Hi, can we reschedule our call to Friday morning? Let me know what time works best for your schedule.",
        "Safe",
    ),
    (
        "Order #40219 confirmed: Your books will ship within 2 business days. You can check order status anytime inside your account.",
        "Safe",
    ),
    (
        "Reminder: Library books borrowed last month are due next week. You can renew them online or at the front desk.",
        "Safe",
    ),
    (
        "Hello everyone, the syllabus revision schedule for the upcoming term has been posted on the notice board.",
        "Safe",
    ),
    (
        "Great work on the presentation today! The structure was clear and easy to follow.",
        "Safe",
    ),
    (
        "Lunch plans for tomorrow? We are thinking of heading to the canteen around 1:15 PM after lectures.",
        "Safe",
    ),
]


def load_emails(csv_path: str | None = None) -> Tuple[List[str], List[str]]:
    """Loads emails and labels ('Phishing' or 'Safe') from CSV if provided, else built-in samples."""
    if not csv_path:
        texts = [t for t, _ in SAMPLE_EMAILS]
        labels = [lbl for _, lbl in SAMPLE_EMAILS]
        return texts, labels

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV dataset not found: {csv_path}")

    texts: List[str] = []
    labels: List[str] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            email_text = (row.get("text") or row.get("email") or "").strip()
            label = (row.get("label") or "").strip()
            if email_text and label in ("Phishing", "Safe"):
                texts.append(email_text)
                labels.append(label)

    if len(texts) < 6:
        raise ValueError("Dataset must contain at least 6 valid rows with 'text' and 'label' ('Phishing'/'Safe').")

    return texts, labels
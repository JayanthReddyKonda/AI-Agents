import os
import smtplib
from dotenv import load_dotenv
from email.message import EmailMessage

load_dotenv(override=True)

EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
EMAIL_SMTP_SERVER = os.getenv("EMAIL_SMTP_SERVER", "smtp.gmail.com")
EMAIL_APP_PASSWORD = os.getenv("EMAIL_APP_PASSWORD")

def send_email( subject, text_body, html_body, email=EMAIL_ADDRESS):
    
    if not EMAIL_ADDRESS or not EMAIL_APP_PASSWORD:
        raise ValueError("EMAIL_ADDRESS and EMAIL_APP_PASSWORD must be set")

    username: str = EMAIL_ADDRESS
    password: str = EMAIL_APP_PASSWORD

    msg = EmailMessage()
    msg["From"] = username
    msg["To"] = email
    msg["Subject"] = subject
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP_SSL(EMAIL_SMTP_SERVER, 465) as smtp:
        smtp.login(username, password)
        smtp.send_message(msg)




import pandas as pd
import random
import string

# -------------------------------
# CONFIG
# -------------------------------
TOTAL_SAMPLES = 1000
PHISHING_RATIO = 0.5
SEED = 42

random.seed(SEED)

# -------------------------------
# BASE TEMPLATES
# -------------------------------
phishing_templates = [
    "Click here to verify your account {url}",
    "Urgent! Your bank password must be updated {url}",
    "You have won a lottery claim now {url}",
    "Confirm your account details immediately {url}",
    "Suspicious login detected verify now {url}",
    "Your account will be suspended click here {url}",
    "Reset your password now {url}",
    "You received a refund claim here {url}",
    "Free gift card available click now {url}",
    "Security alert verify your identity {url}",
    "Account locked! login now {url}",
    "Unusual activity detected please confirm {url}"
]

safe_templates = [
    "Meeting scheduled at {time}",
    "Lunch at {time} works for me",
    "Project update attached",
    "Let's discuss the report tomorrow",
    "Call me when you are free",
    "Reminder for team meeting",
    "Please review the document",
    "Happy birthday have a great day",
    "See you at the event",
    "Thanks for your help",
    "Team sync scheduled for {time}",
    "Sharing notes from meeting"
]

urls = [
    "http://secure-login.com",
    "http://verify-account.xyz",
    "http://bank-update.co",
    "http://login-alert.net",
    "http://freegift.click",
    "http://auth-confirm.io"
]

times = ["10 AM", "2 PM", "5 PM", "tomorrow", "next week"]

# -------------------------------
# NOISE ENGINE (REALISM BOOST)
# -------------------------------
def add_noise(text):
    # Random casing
    if random.random() < 0.3:
        text = text.upper()
    elif random.random() < 0.3:
        text = text.capitalize()

    # Random punctuation spam
    if random.random() < 0.3:
        text += "!!!"

    # Random typo simulation
    if random.random() < 0.2:
        text = text.replace("e", "3").replace("a", "@")

    return text


# -------------------------------
# OBFUSCATION ENGINE (PHISHING STYLE)
# -------------------------------
def obfuscate_url(url):
    if random.random() < 0.5:
        return url.replace("http", "hxxp")
    if random.random() < 0.5:
        return url.replace(".", "[.]")
    return url


# -------------------------------
# GENERATION
# -------------------------------
def generate_sample(is_phishing):
    if is_phishing:
        template = random.choice(phishing_templates)
        url = obfuscate_url(random.choice(urls))
        text = template.format(url=url)
    else:
        template = random.choice(safe_templates)
        text = template.format(time=random.choice(times))

    text = add_noise(text)
    return text


# -------------------------------
# MAIN GENERATION LOOP
# -------------------------------
data = []

num_phishing = int(TOTAL_SAMPLES * PHISHING_RATIO)
num_safe = TOTAL_SAMPLES - num_phishing

for _ in range(num_phishing):
    data.append((generate_sample(True), "phishing"))

for _ in range(num_safe):
    data.append((generate_sample(False), "safe"))

# Shuffle dataset
random.shuffle(data)

# Convert to DataFrame
df = pd.DataFrame(data, columns=["text", "label"])

# -------------------------------
# SAVE
# -------------------------------
df.to_csv("data/raw_emails.csv", index=False)

print(f"✅ Generated {len(df)} samples")
print(f"Phishing: {num_phishing}, Safe: {num_safe}")
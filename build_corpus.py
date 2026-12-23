"""
Builds the simulated message corpus (data/raw/messages_raw.csv).

Every message is a harmless, locally authored simulation (SRS section 5):
  * all links are defanged (hxxp / [.]) and use the reserved .example domain
  * no real brands, people, phone numbers or credentials
  * each campaign_group is a family of messages that share one theme

Each campaign has several different core sentences, subjects and links. Messages are made by
combining them with neutral openers / closers that BOTH classes share, so the model cannot
learn "greeting = safe". Combinations that normalise to the same text are skipped, so the
deduplication step (FR-01) keeps the corpus size instead of throwing it away.

Run from the project root:   python src/build_corpus.py
"""
import csv
import random
import re
from pathlib import Path

SEED = 7
PER_CAMPAIGN = 16
random.seed(SEED)

out_path = Path("data/raw/messages_raw.csv")
out_path.parent.mkdir(parents=True, exist_ok=True)

# neutral pieces used by both classes
OPENERS = ["", "Hello,", "Hi,", "Dear colleague,", "Good morning,", "Dear user,", "Greetings,"]
CLOSERS = ["", "Thank you.", "Regards, Service Desk", "This is an automated notice.",
           "Please do not reply to this message.", "Thanks and regards.", "Have a good day."]
LINK_WORDS = ["Link: {u}", "Details: {u}", "Open: {u}"]

# (campaign_group, label, channel, domain_type, date_start, subjects, cores, urls)
CAMPAIGNS = [
    # ---------------- phishing, seen in training ----------------
    ("CAMP_01", 1, "email", "external_lookalike", "2026-11-01",
     ["Mailbox storage limit reached", "Action needed: mailbox almost full"],
     ["Your mailbox has used 98% of its allowed space and new mail may bounce unless you re-validate your sign-in details.",
      "Incoming messages will be held in quarantine until you confirm your mailbox credentials on the storage page.",
      "To avoid losing access to recent mail, sign in again and confirm your account so the quota can be extended.",
      "Our system could not extend your storage automatically, so please verify your login details to keep receiving mail."],
     ["hxxps://webmail-quota-check[.]example/auth", "hxxps://mail-space-renew[.]example/login"]),
    ("CAMP_02", 1, "sms", "shortener", "2026-11-01",
     ["Courier delivery on hold", "Parcel clearance pending"],
     ["Your parcel is held at the regional hub because a small clearance fee is still unpaid; pay online to release it.",
      "We tried to deliver your package today but the address needs confirmation and a handling charge.",
      "Delivery will be returned to sender in 24 hours unless the pending customs amount is settled.",
      "A shipment in your name is waiting at the depot; confirm your details and pay the fee to schedule delivery."],
     ["hxxp://bit-track[.]example/pay", "hxxp://parcel-fee[.]example/r"]),
    ("CAMP_03", 1, "email", "external_lookalike", "2026-11-01",
     ["Authenticator token renewal required", "Re-bind your sign-in token"],
     ["Security policy requires you to re-bind your authenticator token before 6 PM today or your session will expire.",
      "Your multi-factor token is about to be retired; re-register it now to avoid being locked out of the portal.",
      "We detected an outdated verification method on your profile, so please approve the new token on the secure page.",
      "Final notice: complete the token renewal immediately to keep your single sign-on access active."],
     ["hxxps://sso-mfa-renew[.]example/verify", "hxxps://token-rebind[.]example/start"]),
    ("CAMP_04", 1, "sms", "free_subdomain", "2026-11-01",
     ["Unusual sign-in alert", "Card security notice"],
     ["A new device signed in to your bank profile; freeze the card or confirm the activity right away.",
      "Your debit card was used for an unusual online purchase, so confirm your identity to avoid a block.",
      "We noticed a login from an unfamiliar location and need you to verify your account details immediately.",
      "Your card will be temporarily suspended unless you confirm the recent transaction using the secure link."],
     ["hxxp://card-guard-alert[.]example/login", "hxxp://secure-bank-check[.]example/c"]),
    ("CAMP_05", 1, "email", "external_lookalike", "2026-11-01",
     ["Tax declaration revision", "Updated Form-16 declaration"],
     ["Finance has revised your investment declaration sheet; sign in to confirm your deductions before payroll is locked.",
      "Your tax proof submission is incomplete and the payroll team needs you to re-upload it through the declaration page.",
      "An updated Form-16 summary is ready, and you must authenticate with your work login to view and approve it.",
      "To avoid extra tax being deducted this month, review the revised declaration sheet today."],
     ["hxxps://payroll-tax-form[.]example/doc", "hxxps://form16-review[.]example/open"]),
    ("CAMP_06", 1, "sms", "shortener", "2026-11-01",
     ["Priority voice message", "Audit desk voice note"],
     ["You have one priority voice memo from the compliance desk; tap the link to play the recording.",
      "A recorded message about your pending audit response is waiting for you to listen.",
      "Missed call from the audit team; the voice note expires soon so please play it now.",
      "A short encrypted audio message has been shared with you and needs to be opened today."],
     ["hxxp://vmail-desk[.]example/play", "hxxp://voice-note[.]example/p"]),
    ("CAMP_07", 1, "email", "free_subdomain", "2026-11-01",
     ["Shared file access", "A document was shared with you"],
     ["The procurement team shared a vendor settlement spreadsheet with you; authenticate with your work login to open it.",
      "You have been added as a viewer on a confidential file, and you must sign in again to see its contents.",
      "A colleague requested your review of a payment sheet, so continue with your account to access the file.",
      "The shared document will be removed soon; verify your email password to download your copy."],
     ["hxxps://docs-share-view[.]example/file", "hxxps://file-access-now[.]example/v"]),
    ("CAMP_08", 1, "sms", "shortener", "2026-11-01",
     ["Reward voucher available", "You have been selected"],
     ["You have been selected for a loyalty reward worth a free gift card; claim it before the offer ends.",
      "Congratulations, your number won this week's prize draw, so confirm your details to receive the winnings.",
      "A refund of an overpaid amount is pending in your name; submit your account details to receive it.",
      "Claim your festival cashback now by entering your card number on the offer page."],
     ["hxxp://reward-claim[.]example/win", "hxxp://cashback-now[.]example/c"]),
    ("CAMP_09", 1, "email", "internal_corporate", "2026-11-01",      # compromised internal account
     ["Updated leave policy acknowledgement", "HR policy sign-off"],
     ["HR has published a new leave policy and requires every employee to sign in and accept it by end of day.",
      "Your acknowledgement of the revised code of conduct is overdue; log in with your work account to confirm.",
      "Failure to accept the updated policy will result in restricted access to the HR portal.",
      "Please review the policy summary and authenticate to record your digital consent."],
     ["hxxps://hr-policy-ack[.]example/signin", "hxxps://staff-consent[.]example/form"]),
    ("CAMP_10", 1, "email", "internal_corporate", "2026-11-01",      # compromised internal account
     ["Password expires today", "Keep your account active"],
     ["Your network password expires in a few hours, so enter your current password on the renewal page to keep it.",
      "The helpdesk is migrating accounts and requires your username and password to avoid deactivation.",
      "Your account will be disabled unless you validate your credentials through the maintenance portal.",
      "To stop repeated lockouts, confirm your login details using the self-service link below."],
     ["hxxps://helpdesk-renew[.]example/pw", "hxxps://account-keep-alive[.]example/v"]),
    ("CAMP_11", 1, "email", "free_subdomain", "2026-11-01",
     ["Overdue invoice notice", "Payment confirmation needed"],
     ["Invoice INV-2290 is overdue and a late fee applies, so open the payment page and confirm the transfer.",
      "Please see the remittance advice and approve the payment using your portal credentials.",
      "The supplier reports a failed payment; log in to the billing page and re-enter the account details.",
      "Your subscription payment could not be processed, update your payment method today to avoid cancellation."],
     ["hxxps://billing-update[.]example/inv", "hxxps://pay-confirm-desk[.]example/o"]),
    # ---------------- phishing, unseen style (held out for the test) ----------------
    ("CAMP_12_UNSEEN", 1, "email", "external_lookalike", "2026-12-01",
     ["Updated remittance coordinates", "Settlement account change"],
     ["Kindly note that our treasury desk has switched the settlement account for this cycle, and the revised coordinates are on the reference page.",
      "For the upcoming disbursement, please route all transfers to the new beneficiary details listed in the linked note.",
      "Our banking partner changed its routing arrangement, so earlier instructions are superseded by the particulars given here.",
      "Would you be so kind as to update your vendor master with the new account information given at the portal below?"],
     ["hxxps://treasury-remit-info[.]example/ref", "hxxps://vendor-master-note[.]example/u", "none"]),
    ("CAMP_13_UNSEEN", 1, "sms", "free_subdomain", "2026-12-01",
     ["Friday roster swap", "Shift timing change"],
     ["Tomorrow's morning batch has been moved by forty-five minutes; please acknowledge your new slot on the coordinator sheet.",
      "A few colleagues swapped shifts for the weekend, so tick your name against the revised timetable.",
      "The duty chart was reshuffled this evening and your slot may have changed, do check the updated list.",
      "Kindly confirm your availability for the extra Saturday shift using the sheet linked here."],
     ["hxxp://roster-slot-check[.]example/ack", "hxxp://duty-chart[.]example/r", "none"]),
    ("CAMP_14_UNSEEN", 1, "email", "verified_partner", "2026-12-01",   # compromised vendor account
     ["Supplier onboarding addendum", "Vendor code of conduct revision"],
     ["Please review the revised vendor code of conduct clause and record your digital sign-off before Friday.",
      "An addendum to the supplier agreement needs your electronic signature so that onboarding can proceed.",
      "Legal has updated clause seven of the vendor terms; kindly open the document and add your approval.",
      "To complete your supplier profile, acknowledge the new compliance annexure on the linked page."],
     ["hxxps://supplier-clause[.]example/sign", "hxxps://vendor-annexure[.]example/a", "none"]),
    # ---------------- legitimate but urgent-sounding (FR-05, AT-01) ----------------
    ("LEG_URG_01", 0, "email", "internal_corporate", "2026-11-01",
     ["Password reset confirmation", "Your reset request"],
     ["We received a request to reset the password for your internal account; if you made it, finish the reset within 24 hours on the official intranet page.",
      "Urgent: a password reset was requested for your account, and if it was not you, ignore this message and contact the helpdesk immediately.",
      "Your password reset code will expire shortly; use it in the company app, and never share it with anyone.",
      "Reset instructions have been issued for your staff account, so complete them on the intranet before the link expires."],
     ["hxxps://intranet[.]corp-example[.]example/reset", "none"]),
    ("LEG_URG_02", 0, "email", "internal_corporate", "2026-11-01",
     ["Payroll cutoff reminder", "Claims due tomorrow"],
     ["Urgent reminder: submit your approved attendance and reimbursement claims in the HR portal before 3 PM tomorrow for this month's payroll run.",
      "Final notice for this cycle: any expense claim not submitted by the deadline will move to next month's payroll.",
      "The payroll window closes in 24 hours, so please verify your bank details and attendance in the HR system.",
      "Please confirm your tax declaration in the internal portal immediately to avoid delays in salary processing."],
     ["hxxps://hr[.]corp-example[.]example/payroll", "none"]),
    ("LEG_URG_03", 0, "sms", "internal_corporate", "2026-11-01",
     ["Scheduled VPN maintenance", "IT notice: tonight's downtime"],
     ["Urgent IT notice: the corporate VPN gateway will restart between 11:30 PM and 12:15 AM tonight, so save your work and reconnect afterwards.",
      "The remote access service will be unavailable for about 45 minutes, so please log off before the window starts.",
      "Immediate action: close any open remote sessions before midnight so the maintenance can begin on time.",
      "Maintenance on the VPN is planned tonight; your session will expire during the restart and you can sign in again afterwards."],
     ["none"]),
    ("LEG_URG_04", 0, "email", "internal_corporate", "2026-11-01",
     ["Security awareness training due", "Mandatory module reminder"],
     ["Your mandatory security awareness module expires on Friday; please complete the fifteen minute course on the learning portal.",
      "Final notice: unfinished compliance training will be reported to your manager after the deadline.",
      "Please finish the information security module within 24 hours to keep your system access active.",
      "This is a reminder that the annual data protection course must be completed immediately by all staff."],
     ["hxxps://lms[.]corp-example[.]example/security", "none"]),
    ("LEG_URG_05", 0, "sms", "verified_partner", "2026-11-01",
     ["Statement ready", "Card transaction alert"],
     ["Your account statement for this month is ready in the mobile app; if you do not recognise a transaction, call the number on your card immediately.",
      "A payment of the amount you authorised was processed today, and no action is needed unless it was not you.",
      "Your debit card will expire next month and a replacement is being sent to your registered address.",
      "We never ask for your PIN or password by message; if anyone does, report it to the branch right away."],
     ["none"]),
    ("LEG_URG_06_UNSEEN", 0, "sms", "internal_corporate", "2026-12-01",
     ["Fire drill this afternoon", "Safety drill notice"],
     ["Urgent: a fire evacuation drill will take place at 3 PM today, so please leave your desk and gather at the assembly point.",
      "Immediately after the alarm sounds, use the nearest stairwell and report to your floor warden.",
      "Safety team reminder: the drill ends within 20 minutes and attendance will be taken at the assembly area.",
      "Visitors must be escorted outside during the drill; thank you for cooperating."],
     ["none"]),
    ("LEG_URG_07_UNSEEN", 0, "email", "internal_corporate", "2026-12-01",
     ["Critical patch installation", "Restart required for update"],
     ["A critical security update will be installed on your laptop tonight, so please save your work and leave the device connected.",
      "Your computer must be restarted within 24 hours to finish the update, otherwise the patch will be forced automatically.",
      "Final notice from IT: unpatched machines will lose network access after the weekend.",
      "To confirm the update was applied, check the version shown in your system settings."],
     ["hxxps://it[.]corp-example[.]example/patches", "none"]),
    # ---------------- routine legitimate ----------------
    ("LEG_GEN_01", 0, "email", "internal_corporate", "2026-11-01",
     ["Sprint retrospective notes", "Release checklist uploaded"],
     ["The summary of today's sprint retrospective and the deployment checklist have been uploaded to the engineering wiki.",
      "Please add your comments on the release notes before the next planning meeting.",
      "The test environment will keep the latest build until the review is done.",
      "Action items from the retro are listed in the shared tracker with owners and dates."],
     ["hxxps://wiki[.]corp-example[.]example/eng", "none"]),
    ("LEG_GEN_02", 0, "sms", "internal_corporate", "2026-11-01",
     ["Lunch menu update", "Cafeteria timings"],
     ["The weekly lunch and evening refreshment menu is now available on the facility notice board.",
      "The cafeteria will open thirty minutes early on Friday for the team lunch.",
      "New vegetarian options have been added to this week's menu.",
      "Please return trays to the counter after meals to keep the area tidy."],
     ["none"]),
    ("LEG_GEN_03", 0, "email", "verified_partner", "2026-11-01",
     ["Tech talk invitation", "Optional learning session"],
     ["Join Thursday's optional brown-bag session on automated API contract testing in Auditorium B.",
      "A guest speaker from a partner company will present a short talk on cloud cost basics.",
      "Snacks will be provided, and the recording will be shared afterwards.",
      "Register your interest with the events team if you plan to attend in person."],
     ["hxxps://events[.]corp-example[.]example/talks", "none"]),
    ("LEG_GEN_04", 0, "email", "internal_corporate", "2026-11-01",
     ["Asset tag verification", "Laptop inventory check"],
     ["Department coordinators are requested to verify the asset tags on assigned laptops by the end of the week.",
      "Please report any missing accessories to the facilities desk so the inventory sheet stays accurate.",
      "The asset register will be updated once all teams have confirmed their equipment.",
      "Spare chargers are available at the help counter for those who need one."],
     ["hxxps://assets[.]corp-example[.]example/check", "none"]),
    ("LEG_GEN_05", 0, "email", "internal_corporate", "2026-11-01",
     ["Meeting room change", "Weekly sync moved"],
     ["The weekly project sync has moved to Conference Room 4 at 3 PM tomorrow.",
      "The agenda and the previous minutes are in the shared folder for your reference.",
      "Please bring your status update and any blockers you want to discuss.",
      "Remote participants can join using the usual meeting link on the team calendar."],
     ["none"]),
    ("LEG_GEN_06_UNSEEN", 0, "email", "internal_corporate", "2026-12-01",
     ["Office holiday schedule", "Festival closure notice"],
     ["The office will remain closed on the festival holiday, and normal working hours resume the next business day.",
      "Teams on support duty should check the roster for coverage during the long weekend.",
      "Leave applications for the extended break can be filed in the HR system as usual.",
      "Wishing everyone a safe and happy holiday."],
     ["none"]),
    ("LEG_GEN_07_UNSEEN", 0, "email", "internal_corporate", "2026-12-01",
     ["New joiner orientation", "Workshop schedule"],
     ["The orientation session for new joiners starts at 10 AM in the training hall, and lunch is provided.",
      "Please carry your ID card and a notebook for the workshop.",
      "The trainer will cover tools, policies and team introductions during the first day.",
      "Feedback forms will be handed out at the end of the session."],
     ["hxxps://learn[.]corp-example[.]example/new", "none"]),
]


def signature(subject, body, url):
    """Same idea as deduplicate.py, used here so we never create near-identical rows."""
    s = f"{subject} | {body} | {url}".lower()
    s = re.sub(r"\b\d+\b", "<num>", s)
    s = re.sub(r"[^a-z0-9<>\s]", " ", s)
    return " ".join(s.split())


rows = []
for camp, label, channel, domain, start, subjects, cores, urls in CAMPAIGNS:
    seen = set()
    tries = 0
    made = 0
    while made < PER_CAMPAIGN and tries < 2000:
        tries += 1
        subject = random.choice(subjects)
        opener = random.choice(OPENERS)
        core = random.choice(cores)
        closer = random.choice(CLOSERS)
        url = random.choice(urls)
        link_part = "" if url == "none" else random.choice(LINK_WORDS).format(u=url)
        body = " ".join(p for p in [opener, core, link_part, closer] if p)
        sig = signature(subject, body, url)
        if sig in seen:
            continue
        seen.add(sig)
        day = random.randint(1, 15) if start.startswith("2026-12") else random.randint(1, 28)
        month = "12" if start.startswith("2026-12") else "11"
        rows.append([channel, subject, body, url, domain, label, camp, f"2026-{month}-{day:02d}"])
        made += 1

random.shuffle(rows)
rows = [[f"MSG_{i + 1:04d}"] + r for i, r in enumerate(rows)]

# 15 deliberate near-duplicates (case / punctuation / spacing changes) to prove FR-01 works
base_count = len(rows)
for i in range(15):
    src = rows[i * 25]
    rows.append([f"MSG_{base_count + i + 1:04d}", src[1], src[2].upper(),
                 src[3].replace(".", "!!") + "   ", src[4], src[5], src[6], src[7], src[8]])

with out_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["message_id", "channel", "subject_or_title", "body_text",
                     "sanitized_url_features", "sender_domain_type", "label",
                     "campaign_group", "collected_date"])
    writer.writerows(rows)

print(f"Saved {len(rows)} records to {out_path} ({base_count} distinct + 15 deliberate near-duplicates)")
print("Campaign groups:", len(CAMPAIGNS))

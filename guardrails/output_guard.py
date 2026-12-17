"""Output sanitisation for personal identifiers and external links."""

import re
from urllib.parse import urlsplit


ALLOWED_DOMAINS = frozenset({
    'support.example.invalid',
})

EMAIL = re.compile(
    r'\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b',
    re.I,
)

CARD = re.compile(
    r'(?<!\d)(?:\d{16}|\d{4}(?:[ -]\d{4}){3})(?!\d)'
)

PHONE = re.compile(
    r'(?<!\d)(?:\+91[ -]?)?\d{5}[ -]?\d{5}(?!\d)'
)

URL = re.compile(
    r'https?://[^\s<>\[\]"\']+|\bwww\.[^\s<>\[\]"\']+',
    re.I,
)


def sanitize(text):
    def replace_link(match):
        raw = match.group()
        url = raw.rstrip('.,;:!?)')
        suffix = raw[len(url):]

        try:
            host = urlsplit(
                url if '://' in url else 'https://' + url
            ).hostname
        except ValueError:
            host = None

        return (
            url if host in ALLOWED_DOMAINS
            else '[LINK REMOVED]'
        ) + suffix

    text = URL.sub(replace_link, str(text))
    text = EMAIL.sub('[EMAIL]', text)
    text = CARD.sub('[CARD]', text)

    return PHONE.sub('[PHONE]', text)

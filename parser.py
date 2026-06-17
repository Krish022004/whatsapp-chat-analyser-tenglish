"""
parser.py — Parse WhatsApp .txt export into a Pandas DataFrame.

Handles both 12hr and 24hr time formats, 2-digit and 4-digit years,
multi-line messages, Unicode LTR marks, and system messages.
"""

import re
import pandas as pd
from datetime import datetime


def _clean_line(line: str) -> str:
    """Strip Unicode control characters (LTR mark, RTL mark, ZWNJ, etc.) from a line."""
    # Remove common Unicode directional/invisible characters
    line = line.replace('\u200e', '')  # Left-to-Right Mark
    line = line.replace('\u200f', '')  # Right-to-Left Mark
    line = line.replace('\u200d', '')  # Zero Width Joiner
    line = line.replace('\u200c', '')  # Zero Width Non-Joiner
    line = line.replace('\u202a', '')  # Left-to-Right Embedding
    line = line.replace('\u202c', '')  # Pop Directional Formatting
    line = line.replace('\u202b', '')  # Right-to-Left Embedding
    line = line.replace('\ufeff', '')  # BOM
    # Normalize various whitespace characters to regular space
    line = line.replace('\u00a0', ' ')  # Non-breaking space
    line = line.replace('\u202f', ' ')  # Narrow no-break space
    return line


# Regex patterns for WhatsApp message formats
# Using \d{2,4} to support both 2-digit and 4-digit years
# Using [\s\u00a0] to match regular and non-breaking spaces
PATTERNS = [
    # 12hr with seconds: [26/12/25, 9:02:54 PM] or [05/01/2025, 2:30:45 PM]
    re.compile(
        r'^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}:\d{2}\s*[APap][Mm])\]\s*(.+?):\s(.+)',
        re.DOTALL
    ),
    # 24hr with seconds: [05/01/2025, 14:30:45] or [05/01/25, 14:30:45]
    re.compile(
        r'^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}:\d{2})\]\s*(.+?):\s(.+)',
        re.DOTALL
    ),
    # 12hr without seconds: [05/01/2025, 2:30 PM] or [05/01/25, 2:30 PM]
    re.compile(
        r'^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2}\s*[APap][Mm])\]\s*(.+?):\s(.+)',
        re.DOTALL
    ),
    # 24hr without seconds: [05/01/2025, 14:30] or [05/01/25, 14:30]
    re.compile(
        r'^\[(\d{1,2}/\d{1,2}/\d{2,4}),\s*(\d{1,2}:\d{2})\]\s*(.+?):\s(.+)',
        re.DOTALL
    ),
    # Without brackets — DD/MM/YYYY, HH:MM - Sender: Message
    re.compile(
        r'^(\d{1,2}/\d{1,2}/\d{2,4}),?\s*(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?)\s*[-–]\s*(.+?):\s(.+)',
        re.DOTALL
    ),
]

# System messages to filter out
SYSTEM_MESSAGES = [
    "messages and calls are end-to-end encrypted",
    "you deleted this message",
    "this message was deleted",
    "<media omitted>",
    "missed voice call",
    "missed video call",
    "changed the subject",
    "changed this group",
    "changed the group name",
    "changed the group description",
    "added you",
    "removed you",
    "left the group",
    "joined using this group",
    "created group",
    "security code changed",
    "voice call,",
    "video call,",
    "poll:",
    "sticker omitted",
    "image omitted",
    "video omitted",
    "audio omitted",
    "document omitted",
    "gif omitted",
    "contact card omitted",
]


def _parse_date(date_str: str) -> datetime:
    """Parse date string in DD/MM/YYYY or DD/MM/YY format."""
    date_str = date_str.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    raise ValueError(f"Cannot parse date: {date_str}")


def _parse_time(time_str: str) -> str:
    """Normalize time string to HH:MM:SS format."""
    # Clean up any extra whitespace
    time_str = re.sub(r'\s+', ' ', time_str.strip())
    for fmt in ("%I:%M:%S %p", "%I:%M:%S%p",
                "%H:%M:%S",
                "%I:%M %p", "%I:%M%p",
                "%H:%M"):
        try:
            t = datetime.strptime(time_str, fmt)
            return t.strftime("%H:%M:%S")
        except ValueError:
            continue
    return time_str


def _is_system_message(msg: str) -> bool:
    """Check if a message is a WhatsApp system message."""
    msg_lower = msg.strip().lower()
    return any(sys_msg in msg_lower for sys_msg in SYSTEM_MESSAGES)


def _is_media(msg: str) -> bool:
    """Check if a message indicates media was shared."""
    msg_lower = msg.strip().lower()
    media_indicators = [
        "<media omitted>", "image omitted", "video omitted",
        "audio omitted", "sticker omitted", "gif omitted",
        "document omitted", "contact card omitted",
    ]
    return any(ind in msg_lower for ind in media_indicators)


def parse_chat(file_content: str) -> pd.DataFrame:
    """
    Parse WhatsApp chat export text into a structured DataFrame.

    Parameters
    ----------
    file_content : str
        Raw text content of the WhatsApp chat export file.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, time, hour, day_of_week,
        sender, message, is_media, word_count
    """
    lines = file_content.split('\n')
    messages = []
    current_msg = None

    for raw_line in lines:
        # Clean Unicode control characters
        line = _clean_line(raw_line).strip()
        if not line:
            continue

        matched = False
        for pattern in PATTERNS:
            match = pattern.match(line)
            if match:
                # Save previous message if exists
                if current_msg is not None:
                    messages.append(current_msg)

                date_str, time_str, sender, message = match.groups()
                current_msg = {
                    'date_str': date_str.strip(),
                    'time_str': time_str.strip(),
                    'sender': sender.strip(),
                    'message': message.strip(),
                }
                matched = True
                break

        if not matched and current_msg is not None:
            # Multi-line message continuation
            current_msg['message'] += '\n' + line

    # Don't forget the last message
    if current_msg is not None:
        messages.append(current_msg)

    if not messages:
        return pd.DataFrame(columns=[
            'date', 'time', 'hour', 'day_of_week',
            'sender', 'message', 'is_media', 'word_count'
        ])

    # Build DataFrame
    records = []
    for msg in messages:
        # Skip system messages
        if _is_system_message(msg['message']):
            continue

        try:
            date = _parse_date(msg['date_str'])
            time_norm = _parse_time(msg['time_str'])
            hour = int(time_norm.split(':')[0])
            day_of_week = date.strftime('%A')
            is_media = _is_media(msg['message'])
            word_count = len(msg['message'].split()) if not is_media else 0

            records.append({
                'date': date,
                'time': time_norm,
                'hour': hour,
                'day_of_week': day_of_week,
                'sender': msg['sender'],
                'message': msg['message'],
                'is_media': is_media,
                'word_count': word_count,
            })
        except (ValueError, IndexError) as e:
            # Skip messages that can't be parsed
            print(f"Skipping message due to parse error: {e}")
            continue

    df = pd.DataFrame(records)

    if not df.empty:
        df['date'] = pd.to_datetime(df['date'])

    return df

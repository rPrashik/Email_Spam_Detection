from email import policy
from email.errors import MessageError
from email.parser import BytesParser
from html.parser import HTMLParser


class PlainTextHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = None

    def handle_starttag(self, tag, attrs):
        if self.hidden is None and tag in {"script", "style", "template"}:
            self.hidden = tag

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None

    def handle_data(self, data):
        if self.hidden is None:
            self.parts.append(data)


def parse_eml(raw):
    try:
        message = BytesParser(policy=policy.default).parsebytes(raw)
        if not message.keys() or message.defects or len(message.get_all("Subject", [])) > 1:
            raise ValueError
        part = message.get_body(preferencelist=("plain", "html"))
        if part is None:
            raise ValueError
        body = part.get_content(errors="replace")
        if part.defects:
            raise ValueError
        if part.get_content_type() == "text/html":
            parser = PlainTextHTML()
            parser.feed(body)
            parser.close()
            body = " ".join(parser.parts)
        subject = str(message.get("Subject", ""))
        if not (subject.strip() or body.strip()):
            raise ValueError
        return subject, body
    except (MessageError, ValueError, LookupError, TypeError, RecursionError) as exc:
        raise ValueError("Upload a valid email with a plain text or HTML message body.") from exc

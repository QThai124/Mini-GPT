"""Explicit training scope for reviewed, source-aligned FineWeb news windows."""
import datetime
import re
from urllib.parse import urlsplit
from data.fineweb_news import SOURCE_SPEC,source_eligible
from data.news_live import publisher_article_key

TRAINING_SOURCE_SPEC=dict(SOURCE_SPEC,publishers=['vietnamnet.vn','vnexpress.net'],
    capture_policy='live_original_publisher_exact_pinned_paragraphs_v1',
    grouping_policy='url_body_and_publisher_article_id_v1')


def training_row_eligible(row,identity_audit_sha256):
    """Check the frozen provenance contract; corpus hashes/audits stay mandatory."""
    try:
        hex64=lambda x:isinstance(x,str) and re.fullmatch(r'[0-9a-f]{64}',x) is not None
        if not source_eligible(row) or row.get('split')!='train':return False
        if not hex64(identity_audit_sha256) or row.get('source_identity_audit_sha256')!=identity_audit_sha256:return False
        if not isinstance(row.get('group_id'),str) or not row['group_id'].startswith('fineweb-source-'):return False
        if type(row.get('raw_row')) is not int or row['raw_row']<0:return False
        if not re.fullmatch(r'<urn:uuid:[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}>',row.get('capture_id','')):return False
        if not hex64(row.get('source_sha256')):return False
        proof=row['capture_proof']
        if (proof.get('method')!='live_original_publisher' or proof.get('article_identity_verified') is not True
                or proof.get('historical_capture_verified') is not False or not hex64(proof.get('body_sha256'))):return False
        key=publisher_article_key(row['url'])
        if urlsplit(proof['final_url']).scheme!='https':return False
        if any(publisher_article_key(proof[k])!=key for k in ['final_url','canonical_url']):return False
        if datetime.datetime.fromisoformat(proof['timestamp']).tzinfo is None:return False
        text=row['text'];a,z=row['source_span'];paragraphs=row['paragraph_spans']
        if not isinstance(text,str) or not 350<=len(text)<=3200:return False
        if type(a) is not int or type(z) is not int or a<0 or z-a!=len(text):return False
        if not paragraphs or paragraphs[0][0]!=a or paragraphs[-1][1]!=z:return False
        cursor=a
        for x,y in paragraphs:
            if type(x) is not int or type(y) is not int or not cursor<=x<y<=z:return False
            if text[cursor-a:x-a].strip() or '\n' in text[x-a:y-a]:return False
            if (x>a and text[x-a-1]!='\n') or (y<z and text[y-a]!='\n'):return False
            cursor=y
        return True
    except (KeyError,ValueError,TypeError,IndexError,AttributeError):
        return False

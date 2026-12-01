"""Fail closed on an explicitly scoped continuation dataset or parent model."""
from pathlib import Path
import hashlib,json
from data.fairytale_scope import source_eligible
from data.news_prose import news_source_eligible, CATEGORIES, SUPPORTED_CATEGORIES
from data.wiki_prose import source_eligible as wiki_source_eligible, SOURCE_SPEC
from data.vnexpress_prose import source_eligible as additional_news_eligible, SOURCE_SPEC as ADDITIONAL_NEWS_SPEC
from data.dantri_prose import source_eligible as dantri_eligible, SOURCE_SPEC as DANTRI_SPEC
from data.fineweb_scope import training_row_eligible as fineweb_eligible, TRAINING_SOURCE_SPEC as FINEWEB_SPEC


def verify_scope(manifest, initial_checkpoint, root='.'):
    scope = manifest.get('scope')
    if scope is None:
        return None  # Historical experiments keep their original contract.
    supported = {'vietnamese_wikipedia', 'vietnamese_fairy_tales', 'vietnamese_news'}
    allowed = set(scope.get('allowed', []))
    if not allowed or not allowed <= supported:
        raise ValueError('Unsupported continuation data scope')
    wiki_source = scope.get('wikipedia_source')
    if wiki_source is not None and wiki_source != SOURCE_SPEC:
        raise ValueError('Unsupported Wikipedia source scope')
    additional_news_source = scope.get('additional_news_source')
    if additional_news_source is not None and additional_news_source != ADDITIONAL_NEWS_SPEC:
        raise ValueError('Unsupported additional news source scope')
    dantri_source = scope.get('dantri_news_source')
    if dantri_source is not None and dantri_source != DANTRI_SPEC:
        raise ValueError('Unsupported Dan Tri news source scope')
    fineweb_source = scope.get('fineweb_news_source')
    fineweb_identity_audit = scope.get('fineweb_identity_audit_sha256')
    if fineweb_source is not None and fineweb_source != FINEWEB_SPEC:
        raise ValueError('Unsupported FineWeb news source scope')
    if fineweb_source is not None:
        if (not isinstance(fineweb_identity_audit, str) or len(fineweb_identity_audit) != 64
                or any(c not in '0123456789abcdef' for c in fineweb_identity_audit)):
            raise ValueError('Missing or invalid FineWeb article-identity audit')
    elif fineweb_identity_audit is not None:
        raise ValueError('FineWeb article-identity audit requires explicit source scope')
    news_categories = scope.get('news_categories', sorted(CATEGORIES))
    if (not isinstance(news_categories, list) or not news_categories
            or any(not isinstance(c, str) or c not in SUPPORTED_CATEGORIES for c in news_categories)
            or len(set(news_categories)) != len(news_categories)):
        raise ValueError('Unsupported or ambiguous news category scope')
    initialization = scope.get('initialization', 'checkpoint')
    if initialization == 'random':
        if initial_checkpoint is not None or scope.get('parent_checkpoint_sha256') is not None:
            raise ValueError('Random initialization cannot have a parent checkpoint')
        initial_hash = None
    elif initialization == 'checkpoint':
        if initial_checkpoint is None:
            raise ValueError('Checkpoint initialization requires the locked parent')
        with Path(initial_checkpoint).open('rb') as f:
            initial_hash = hashlib.file_digest(f, 'sha256').hexdigest()
        if initial_hash != scope.get('parent_checkpoint_sha256'):
            raise ValueError('Initial checkpoint is outside the locked data lineage')
    else:
        raise ValueError('Unsupported initialization policy')
    record = manifest['split']['files']['train']
    path = Path(root)/record['file']
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != record['sha256']:
            raise ValueError('Training file differs from scoped manifest')
    counts = {kind: 0 for kind in allowed}
    with path.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            category = row.get('data_category')
            if category not in allowed:
                valid = False
            elif category == 'vietnamese_wikipedia':
                valid = (row.get('source') == 'v3-wikipedia-train' if wiki_source is None
                         else wiki_source_eligible(row))
            elif category == 'vietnamese_fairy_tales':
                valid = (row.get('source') == 'vietgpt/truyencotich_vi'
                         and source_eligible(dict(row, content=row.get('text'))))
            elif category == 'vietnamese_news':
                valid = (news_source_eligible(row, categories=news_categories)
                         or (additional_news_source is not None and additional_news_eligible(row))
                         or (dantri_source is not None and dantri_eligible(row))
                         or (fineweb_source is not None and fineweb_eligible(row, fineweb_identity_audit)))
            else:
                valid = False
            if not valid:
                raise ValueError(f"Out-of-scope training record: {row.get('id')}")
            counts[category] += 1
    if sum(counts.values()) != record['articles'] or not all(counts.values()):
        raise ValueError('Scoped training counts or required sources differ')
    return dict(parent_checkpoint_sha256=initial_hash, rows_by_category=counts)

"""Locate a preceding ZipNum entry with bounded reads of a sorted index."""
from bisect import bisect_right
import re
from urllib.parse import urlsplit


def simple_surt(url):
    """Only the ASCII, query-free news URLs used by this source study."""
    u=urlsplit(url)
    if (u.scheme not in {'http','https'} or not u.hostname or u.port is not None
            or u.username is not None or u.password is not None or u.query or u.fragment
            or not u.path.isascii() or '%' in u.path):
        raise ValueError('URL needs unsupported canonicalization')
    return ','.join(reversed(u.hostname.removeprefix('www.').split('.')))+')'+(u.path or '/').lower()


def parse_entry(line):
    parts=line.decode('utf8').split('\t')
    if len(parts)<4 or not re.fullmatch(r'cdx-\d+\.gz',parts[1]):raise ValueError('Invalid cluster entry')
    offset,length=int(parts[2]),int(parts[3])
    if offset<0 or not 0<length<=8_000_000:raise ValueError('Invalid index range')
    return dict(key=parts[0],part=parts[1],offset=offset,length=length)


def locate_block(read_range,size,key,*,chunk_size=65536,overlap=16384):
    """Return the greatest index key <= target; range ends are inclusive.

    Overlap retains complete lines crossing chunk boundaries. A malformed or
    unsupported long line fails instead of guessing a neighbouring block.
    """
    if size<=0 or chunk_size<=0 or overlap<=0:raise ValueError('Invalid index dimensions')
    target=key.encode('utf8');lo=0;hi=(size-1)//chunk_size;best=None
    while lo<=hi:
        mid=(lo+hi)//2;start=mid*chunk_size;end=min(size-1,start+chunk_size+overlap-1)
        raw=read_range(start,end)
        if len(raw)!=end-start+1:raise ValueError('Incomplete index range')
        if start:
            split=raw.find(b'\n')
            if split<0:raise ValueError('Unsupported long index line')
            raw=raw[split+1:]
        if end<size-1:
            split=raw.rfind(b'\n')
            if split<0:raise ValueError('Unsupported long index line')
            raw=raw[:split]
        lines=raw.splitlines()
        if not lines:
            # The last partial chunk can contain only the end of the previous
            # line. Its preceding chunk includes that full line via overlap.
            hi=mid-1;continue
        keys=[line.split(b'\t',1)[0] for line in lines]
        if keys!=sorted(keys):raise ValueError('Unsorted cluster range')
        if target<keys[0]:hi=mid-1;continue
        index=bisect_right(keys,target)-1;entry=parse_entry(lines[index])
        if best is None or entry['key']>best['key']:best=entry
        if index<len(keys)-1:return best
        lo=mid+1
    return best

from bisect import bisect_right
import random,unittest
from data.crawl_index import locate_block,simple_surt


class CrawlIndexTests(unittest.TestCase):
    def test_range_lookup_matches_full_index_at_boundaries_and_gaps(self):
        rng=random.Random(19062)
        keys=[f'net,example)/{i:05d}'+'a'*rng.randrange(1,30)+' 20200601000000' for i in range(137)]
        raw=('\n'.join(k+f'\tcdx-00001.gz\t{i*101}\t101\t{i}' for i,k in enumerate(keys))+'\n').encode()
        for size in [64,117,256,4096]:
            for target in ['!',*keys,*[k+'z' for k in keys],'zzzz']:
                actual=locate_block(lambda a,b:raw[a:b+1],len(raw),target,chunk_size=size,overlap=128)
                j=bisect_right(keys,target)-1
                self.assertEqual(None if actual is None else actual['offset'],None if j<0 else j*101,(size,target))

    def test_rejects_incomplete_or_malformed_range(self):
        with self.assertRaisesRegex(ValueError,'Incomplete'):locate_block(lambda a,b:b'abc',100,'z')
        raw=b'key\t../../other.gz\t0\t100\n'
        with self.assertRaisesRegex(ValueError,'Invalid'):locate_block(lambda a,b:raw[a:b+1],len(raw),'z')

    def test_supported_news_url_canonicalization(self):
        self.assertEqual(simple_surt('http://giaitri.vnexpress.net/tin-tuc/A-123.html'),'net,vnexpress,giaitri)/tin-tuc/a-123.html')
        self.assertEqual(simple_surt('https://www.vietnamnet.vn/a-123.html'),'vn,vietnamnet)/a-123.html')
        for url in ['https://vnexpress.net/a?x=1','https://vnexpress.net/%20x','https://user@vnexpress.net/a']:
            with self.assertRaises(ValueError):simple_surt(url)


if __name__=='__main__':unittest.main()

#!/usr/bin/env python3
"""Discover/download openly licensed Commons audio by Russian bird species.

Commons contains individual media, not a balanced curated dataset. Every accepted
file gets an attribution sidecar and must be reviewed before scientific use.
"""
from __future__ import annotations

import argparse, hashlib, html, json, re, sys, tempfile, time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.validate_dataset import load_whitelist

API='https://commons.wikimedia.org/w/api.php'
UA='PhoenixBolotniCoursework/1.0 (open educational bird-acoustics research)'
SUFFIXES={'.wav','.ogg','.oga','.mp3','.flac','.opus'}
SYNONYMS={
    'anas_platyrhynchos':['Anas platyrhynchos'],
    'ardea_cinerea':['Ardea cinerea'],
    'carduelis_carduelis':['Carduelis carduelis'],
    'coloeus_monedula':['Coloeus monedula','Corvus monedula'],
    'columba_palumbus':['Columba palumbus'],
    'corvus_frugilegus':['Corvus frugilegus'],
    'fringilla_coelebs':['Fringilla coelebs'],
    'hirundo_rustica':['Hirundo rustica'],
    'luscinia_luscinia':['Luscinia luscinia'],
    'luscinia_svecica':['Luscinia svecica'],
    'motacilla_alba':['Motacilla alba'],
    'parus_major':['Parus major'],
    'pica_pica':['Pica pica'],
    'strix_aluco':['Strix aluco'],
    'turdus_merula':['Turdus merula'],
    'turdus_ruficollis':['Turdus ruficollis'],
}

def get(params):
    last_error=None
    for attempt in range(5):
        try:
            req=Request(API+'?'+urlencode(params),headers={'User-Agent':UA})
            with urlopen(req,timeout=30) as r:return json.load(r)
        except Exception as exc:
            last_error=exc
            # Commons may rate-limit unauthenticated burst queries; back off politely.
            if attempt < 4: time.sleep(8 * (attempt + 1))
    raise last_error

def plain(s):
    return re.sub(r'\s+',' ',re.sub(r'<[^>]+>',' ',html.unescape(s or ''))).strip()

def download_file(url, target):
    if target.exists() and target.stat().st_size > 0:
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    last_error=None
    for attempt in range(6):
        try:
            req=Request(url,headers={'User-Agent':UA})
            with urlopen(req,timeout=90) as response:
                data=response.read()
            if not data:
                raise IOError('empty media response')
            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
                tmp.write(data)
                temp_path=Path(tmp.name)
            temp_path.replace(target)
            return True
        except Exception as exc:
            last_error=exc
            if attempt < 5:
                delay=min(90, 15 * (attempt + 1))
                print(f'  download retry in {delay}s: {exc}')
                time.sleep(delay)
    print(f'  download skipped after retries: {last_error}')
    return False

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--whitelist',default='species/ru_birds_whitelist.json')
    p.add_argument('--data-dir',default='dataset_pilot')
    p.add_argument('--species',default='')
    p.add_argument('--max-per-species',type=int,default=12)
    p.add_argument('--max-searches',type=int,default=8,help='Limit API calls to avoid Commons rate limits')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--require-russia',action='store_true',help='Only accept pages whose description explicitly identifies a Russian location')
    a=p.parse_args(); wl=load_whitelist(Path(a.whitelist)); dest=Path(a.data_dir)
    species=[x.strip() for x in a.species.split(',') if x.strip()] if a.species else sorted(SYNONYMS)
    species=species[:max(0,a.max_searches)]
    all_manifest=[]
    for slug in species:
        if slug not in wl: print('skip not whitelist:',slug);continue
        scientific=slug.replace('_',' ')
        hits=[]
        for synonym in SYNONYMS.get(slug,[scientific]):
            q={'action':'query','format':'json','list':'search','srsearch':f'filetype:audio "{synonym}"','srnamespace':6,'srlimit':30}
            try: hits.extend(get(q).get('query',{}).get('search',[]))
            except Exception as e: print('search error',slug,repr(e)); break
            time.sleep(5)
        titles=[]
        for h in hits:
            title=h['title']
            if any(syn.lower() in title.lower() for syn in SYNONYMS.get(slug,[scientific])) and title not in titles: titles.append(title)
        time.sleep(3)
        accepted=[]
        seen_recordings=set()
        for start in range(0,len(titles),6):
            batch=titles[start:start+6]
            try:
                pages=get({'action':'query','format':'json','titles':'|'.join(batch),'prop':'imageinfo','iiprop':'url|extmetadata'})['query']['pages'].values()
            except Exception as e: print('metadata error',slug,repr(e));break
            for page in pages:
                info=page.get('imageinfo',[{}])[0]; meta=info.get('extmetadata',{})
                lic=plain(meta.get('LicenseShortName',{}).get('value',''))
                url=info.get('url',''); suffix=Path(url.split('?',1)[0]).suffix.lower()
                # Avoid NC/ND and non-CC media in the training subset.
                normalized=lic.lower().replace(' ','').replace('-','').replace('_','')
                allowed = any(x in normalized for x in ('cc0','ccby','attribution','publicdomain'))
                excluded = any(x in normalized for x in ('ccbync','ccbyncsa','ccbynd','noncommercial','noderivatives'))
                if suffix not in SUFFIXES or not allowed or excluded: continue
                # Wikimedia often has MP3 and OGG copies of the same XC recording.
                xc_match=re.search(r'XC\s*0*(\d+)',page['title'],re.IGNORECASE)
                source_id=f"XC{xc_match.group(1)}" if xc_match else page['title'].casefold()
                if source_id in seen_recordings: continue
                seen_recordings.add(source_id)
                record={'species':slug,'scientific_name':scientific,'title':page['title'],'url':url,
                    'description_url':info.get('descriptionurl',''),'license':lic,
                    'artist':plain(meta.get('Artist',{}).get('value','')),
                    'description':plain(meta.get('ImageDescription',{}).get('value','')),
                    'recording_id':source_id,
                    'label_source':'Commons search title contains binomial; manual review required'}
                if a.require_russia and not re.search(r'\b(russia|russian federation|moscow|tula|tver|bryansk|kaluga|chukotka|yakutia|karelia|astrakhan|chuvashia)\b',record['description'].lower()):
                    continue
                record['location_verified_from_description']=bool(re.search(r'\b(russia|russian federation|moscow|tula|tver|bryansk|kaluga|chukotka|yakutia|karelia|astrakhan|chuvashia)\b',record['description'].lower()))
                record['reviewed']=False
                accepted.append(record)
            time.sleep(1)
            if len(accepted)>=a.max_per_species:break
        accepted=accepted[:a.max_per_species]
        print(f'{slug}: {len(accepted)} accepted audio file(s) of {len(titles)} title matches')
        species_downloaded=[]
        for idx,rec in enumerate(accepted):
            stable_id=hashlib.sha1(rec['recording_id'].encode('utf-8')).hexdigest()[:10]
            rec['filename']=f'commons_{slug}_{stable_id}{Path(rec["url"].split("?",1)[0]).suffix.lower()}'
            print(' ',rec['license'],rec['title'],rec['description_url'])
            all_manifest.append(rec)
            if not a.dry_run:
                folder=dest/slug
                if download_file(rec['url'],folder/rec['filename']):
                    (folder/(rec['filename']+'.json')).write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
                    species_downloaded.append(rec)
                    time.sleep(3)
        if not a.dry_run:
            folder=dest/slug
            folder.mkdir(parents=True,exist_ok=True)
            (folder/'attribution.json').write_text(json.dumps(species_downloaded,ensure_ascii=False,indent=2),encoding='utf-8')
    if not a.dry_run:
        dest.mkdir(parents=True,exist_ok=True)
        # Rebuild from successfully downloaded per-species manifests, so a rate
        # limit never leaves an apparently complete attribution list for missing files.
        downloaded=[]
        for manifest_path in sorted(dest.glob('*/attribution.json')):
            downloaded.extend(json.loads(manifest_path.read_text(encoding='utf-8')))
        (dest/'attribution.json').write_text(json.dumps(downloaded,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Total accepted:',len(all_manifest),'(review metadata and labels before model training)')

if __name__=='__main__':main()

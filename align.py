from pathlib import Path
import difflib, json, subprocess as sp, unicodedata as ud, re, hashlib
import numpy as np
from faster_whisper import WhisperModel
def norm(w):return re.sub(r'[^\w]','',ud.normalize('NFC',w).casefold())
def simple(w):return ''.join(c for c in ud.normalize('NFD',norm(w)) if not ud.combining(c)).replace('đ','d')
audio=np.frombuffer(sp.check_output(['ffmpeg','-loglevel','error','-i','voice.wav','-ar','16000','-ac','1','-f','f32le','-']),dtype='<f4')
lines=Path('script.txt').read_text(encoding='utf8').splitlines()
target=' '.join(lines).split()
model=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=3)
segments,_=model.transcribe(audio,language='vi',word_timestamps=True,beam_size=5,condition_on_previous_text=False,initial_prompt="Mi, ông Bảy, nói xạo, khai thiệt. Quạc! Ủa cô? Đùi gà. Nón len. Cái rụp.")
raw=[dict(w=w.word.strip(),s=round(w.start,3),e=round(w.end,3)) for seg in segments for w in seg.words if norm(w.word)]
Path('recognized.json').write_text(json.dumps(raw,ensure_ascii=False),encoding='utf8')
def fit():
    match=difflib.SequenceMatcher(a=list(map(simple,target)),b=[simple(w['w']) for w in raw],autojunk=False)
    result=[None]*len(target)
    for typ,i,j,x,y in match.get_opcodes():
        if typ=='equal' or (typ=='replace' and j-i==y-x):
            for a,b in zip(range(i,j),range(x,y)):
                result[a]=dict(w=target[a],s=raw[b]['s'],e=raw[b]['e'],source='whisper' if typ=='equal' else 'corrected')
        if typ!='equal':print(typ,i,j,' '.join(target[i:j]),'<-', ' '.join(w['w'] for w in raw[x:y]))
    print('Alignment',match.ratio(),'count',len(target),len(raw))
    if match.ratio()<.9:raise ValueError('Review audio mismatch before rendering')
    for k,w in enumerate(result):
        if w is not None and w['e']-w['s']<.025:result[k]=None
    k=0
    while k<len(result):
        if result[k]:k+=1;continue
        j=k+1
        while j<len(result) and not result[j]:j+=1
        left=result[k-1]['e'] if k else 0
        right=result[j]['s'] if j<len(result) else len(audio)/16000
        if right-left<.06*(j-k):
            if k:left=result[k-1]['s']; k-=1
            if j<len(result):right=result[j]['e'];j+=1
        dt=(right-left)/(j-k)
        for a in range(k,j):result[a]=dict(w=target[a],s=round(left+(a-k)*dt,3),e=round(left+(a-k+1)*dt,3),source='segment')
        k=j
    assert all(w['e']>w['s']>=0 and (i==0 or w['s']>=result[i-1]['e']-.001) for i,w in enumerate(result))
    print('longest pause',max(b['s']-a['e'] for a,b in zip(result,result[1:])), 'speed',len(target)*16000/len(audio),'segment shares',sum(w['source']=='segment' for w in result))
    Path('words.json').write_text(json.dumps(result,ensure_ascii=False,indent=1),encoding='utf8')
    Path('voice.sha256').write_text(hashlib.sha256(Path('voice.wav').read_bytes()).hexdigest())
fit()

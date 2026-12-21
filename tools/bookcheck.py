#!/usr/bin/env python3
"""Scores every position of openings.js with a strong engine (first argument)
and writes scored.json for bookfilter.py."""
import json,re,subprocess,sys,threading,queue
raw=open('openings.js').read(); body='\n'.join(l for l in raw.split('\n') if not l.lstrip().startswith('//'))
book=json.loads(body[body.index('{'):body.rindex('}')+1])
def norm(key):
    b,s,c,ep=key.split()
    if ep!='-':
        rows=b.split('/'); r=rows[3 if ep[1]=='6' else 4]; line=''.join('.'*int(x) if x.isdigit() else x for x in r); f=ord(ep[0])-97
        p='P' if ep[1]=='6' else 'p'
        if not any(0<=g<8 and line[g]==p for g in(f-1,f+1)): ep='-'
    return ' '.join((b,s,c,ep))
new={}
for k,v in book.items():
    t=new.setdefault(norm(k),{})
    for m,w in v.items(): t[m]=t.get(m,0)+w
print(len(book),'keys ->',len(new),'moves',sum(map(len,new.values())))
q=queue.Queue()
for k in new: q.put(k)
res={}
def work():
    p=subprocess.Popen([sys.argv[1]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def s(x): p.stdin.write(x+'\n'); p.stdin.flush()
    s('setoption name Hash value 64'); s('setoption name MultiPV value 6')
    while True:
        try: k=q.get_nowait()
        except queue.Empty: break
        s('ucinewgame'); s('position fen '+k+' 0 1'); s('go nodes 1500000'); sc={}
        for l in p.stdout:
            if l.startswith('bestmove'): break
            m=re.search(r' multipv (\d+) score (cp|mate) (-?\d+) .* pv (\S+)',l)
            if m and 'bound' not in l: sc[int(m[1])]=(m[4],int(m[3]) if m[2]=='cp' else 9999*(1 if int(m[3])>0 else -1))
        res[k]=list(sc.values())
    s('quit')
T=[threading.Thread(target=work) for _ in range(23)]
[t.start() for t in T];[t.join() for t in T]
json.dump({'book':new,'res':res},open('scored.json','w')); print('scored',len(res))

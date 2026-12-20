from qwen import *
if __name__=='__main__':
    llm=load()
    m=json.load(open('results/metrics.json'))
    a=json.load(open('results/audit.json'))
    evidence=json.dumps({'n':m['test'],'correct_and_returned':{k:m['modes'][k] for k in ('base','features1','basic','features0','union','direct','long','base+direct','features1+direct','adaptive+long','counts_adaptive+long')},'delta_and_95pct_intervals_in_points':a['ci'],'image_128':a['vision']})
    intro='Review this exploratory geometry study. You only have the provided data. Frozen Qwen3.5-4B plus linear head trained on development tool outcomes for 179 examples. Reused historical test split of annotated single-angle items. features1=one learned Qwen choice after base failure, features0=no feedback, basic=count vector, union=all tools after base, adaptive=try features1 then union. +direct adds unverified greedy numerical fallback 256 tokens. +long reruns truncated answers with cap 1024. Others return exact linear witnesses conditional on geometric assumptions. 5000 paired group bootstraps.\n'
    parts=['Critique whether the evidence supports an advantage specifically due to Qwen routing. Name one falsifiable next test.','Critique whether algebraic replay can certify end-to-end image solving. Find the main failure mode and one concrete control.']
    prompts=[intro+evidence+'\n'+x+' Reply in under 180 English words. Cite only numbers given.' for x in parts]
    out=query(llm,prompts,480)
    Path('review-stage/qwen_review.json').write_text(json.dumps([dict(prompt=p,**r) for p,r in zip(prompts,out)],indent=1,ensure_ascii=False))

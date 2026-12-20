from qwen import *
if __name__=='__main__':
    llm=load()
    m=json.load(open('results/metrics.json'))['modes']
    a=json.load(open('results/audit.json'))
    prompts=[
      'Review this claim: the 4B Qwen selector beats predicate-count selection on a one-tool geometry task. Both systems use the same verifier. Qwen has %d correct, counts have %d correct on 2410 inputs. The 95 percent paired interval for Qwen minus counts, in percentage points, is %s. Say supported or unsupported, and suggest one further test in under 60 words.'%(m['features1'][0],m['basic'][0],a['ci']['features1 vs basic'][1:]),
      'A geometry solver replays linear combinations of parsed equations. On 128 images it returns 27 witnesses of which 12 agree with labels. The model repeats all 3 example shapes on 30 of 128 inputs. Explain in under 70 words why a valid linear combination may still yield a wrong answer and propose a control. Do not invent numbers.'
    ]
    out=query(llm,prompts,192)
    Path('review-stage/recheck.json').write_text(json.dumps([dict(prompt=p,**r) for p,r in zip(prompts,out)],indent=1))

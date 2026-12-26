import sys; sys.path[:0]=['.']; import roomE_field as R
for rich,drain,slow in (((.04,.08),(.012,.012),(20,60)),((.04,.06),(.015,.015),(40,80)),((.02,.05),(.010,.010),(20,60)),((.03,.05),(.012,.012),(60,120))):
    R.RICH,R.DRAIN,R.SLOW=rich,drain,slow; print('food',rich,'drain',drain,'grows again after',slow)
    for nm in ('coin','sits','walks when low','always walks','walks till food is near','map, sits when full','map, looks round when full'): print('  ',R.scripted(nm,3000),flush=True)

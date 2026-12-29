import re
s=open('howl.h',encoding='utf-8').read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
i=s.index('/* The howl (12-29;'); j=s.index('#include <stdio.h>')
s=s[:i]+'''/* The howl (12-29; first drawing 15:09 Korea, this one 15:56), after the doubter found that the ring's inside can go round while its hand hardly moves.
   A microphone and a loudspeaker howl only through the room: the power is in the loudspeaker alone.  The same here: the inside has no power of its own.

     p  = T(W x)                          the old law, unchanged ;  f = C p : what it foretells it will hear
     x' = c (p - G C'f) + G C's           s : what is heard ;  G = |s|2/(|s|2+KAPPA|f|2) : a sound far softer than the foretold tells nothing, any other takes its place
                                          c <= 1 is as large as it can be with |c (p - G C'f)| <= RHO |x| : what no sound renews may only fade
     so, whatever the wires are,          |x'| <= RHO |x| + |s|        (*)
     and the only power there is comes by way of hand, world and ear, or from somebody else.

     one number says whose sound it is :  q = s - D a's (what its own strokes do not explain) ,  u = |q|2/(|q|2+|D a's|2+w2) : how much of it is not mine
     the inside learns                    by u2         (the old two-speed law)
     the hand makes true what is foretold by (1-u)2     (D : its own table of what its strokes bring, all told)
     the table learns                     by 1-u        and its certainty wears only while it strikes and something else comes back

   No turns, no catch, no waiting, no counting of looks.  Asleep: the old loop, unchanged. */
'''+s[j:]
r('''#ifndef FID
#define FID .01
#endif
''','''#ifndef FID
#define FID .01
#endif
#ifndef KAPPA
#define KAPPA .04
#endif
''')
i=s.index('#ifdef TAIL\n'); j=s.index('#else\n        double A[M][M+1],E[M][L]'); s=s[:i]+s[j+len('#else\n'):]
r('''aa+=a[l]*a[l]; }
#endif
''','''aa+=a[l]*a[l]; }
''')
r('''#ifdef U2
        learnt(&b->l,k,g,f,s,u*u);
#else
        learnt(&b->l,k,g,f,s,u);
#endif''','''        learnt(&b->l,k,g,f,s,u*u);''')
r('''#ifdef KAPPA
    double ff=0; for(int m=0;m<M;m++) ff+=f[m]*f[m]; const double G=ss/(ss+KAPPA*ff+1e-300);
#else
    const double G=ss/(ss+w2);
#endif
''','''    double ff=0; for(int m=0;m<M;m++) ff+=f[m]*f[m]; const double G=ss/(ss+KAPPA*ff+1e-300);
''')
r("What older strokes still bring is taken off. */","*/")
open('howl.h','w',encoding='utf-8',newline='\n').write(s)

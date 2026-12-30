D = 'WORK/life_home/'; R = {}
for l in open(D + 'day1_swap.txt', encoding='utf-8'):
    q = [x.strip() for x in l.split(' | ')]
    if len(q) == 5 and '(+-0' in q[2]: a = q[0].split(); R[a[0], a[1], a[2]] = float(q[2].split()[0]), float(q[2].split('+-')[1].strip(')')), q[3], q[4]
t = ''
for l, b, d in (('ㅏ', 'homen', 'day1/d8.pt#0@4286n'), ('ㅑ', '4283', 'day1/d8.pt#5@4283n'), ('ㅏ', '4284', 'day1/d8.pt#8@4284n'), ('ㅑ', '4285', 'day1/d8.pt#12@4285n')):
    B, Q = R[l, b, 'own'][0], R[l, d, 'own'][0]; g = Q - B; t += f"  {b:6s} birth {B:.3f}, after the day {Q:.3f} | up2 (the name the learnt brain would say) {(R[l, b, d][0] - B) / g:+.2f} | up (always the right name) {(R[l, b, 'right'][0] - B) / g:+.2f} | down (the learnt one with the name its birth would say) {(Q - R[l, d, b][0]) / g:+.2f} | the learnt one, always right: {R[l, d, 'right'][0] - Q:+.3f}\n"
print(t)
p = D + 'day1_before.txt'; s = open(p, encoding='utf-8').read().rstrip('\n') + "\n\nREAD 08:59: is the right name the CAUSE (day1_swap.txt ; dice 977, 32 lives, the line of the lead, 08:43: over .7 of the gain = cause, under .3 = goes along)\n" + t + """  up2, the one to be read first: under .3 in three births of four: the name alone GOES ALONG.  A perfect name at every covered look gives back a third to a half.  Taken away from a learnt one it costs two to three times all she had gained.
  So the name is needed and is not enough.  Why: whoever names rightly and whose hand then turns away shuts the glass again (ONCE).  What the day changed must be what moves hand and mouth together: the wish that no longer wears away (ga, 08:49).
  (down is no clean mirror: the brain of birth, looking on while the learnt hand is stopped again and again, loses its wish faster than in a life of its own: it names the food at .15 of its words there, .36 to .44 at home.)

THE HAND TOO  (written 09:00, before anything of it ; swap_word.py hand= both= ; dice 978, 32 lives, 3,600 looks)
  At covered looks only, the brain of birth is given: the learnt one's word (again) ; its hand ; both.  And the learnt one: hand and word of its birth.  Everywhere else each lives as itself.
  LINE  both gives back more than .7 of the gain in three births of four: then what the day taught sits at the covered looks, and it is one thing for hand and mouth.  Under .3: it sits elsewhere.
        word alone under .3 in three of four, once more.  The hand alone: I guess between .3 and .7.

THE EAR, A SECOND NAME  (ga, 08:58, his own program, dice 1121, 24 lives, both deafened, written before it ran): grown up hearing .841 .695 .612 .585, grown up deaf .942 .912 .913 .605 ; the same three make up for it and the same one does not.  With the ear given back the hearing one is better in three (.972/.950 .943/.893 .974/.909 ; 4283 .912/.951): 'made up for', not 'has no need of it'.
"""
open(p, 'w', encoding='utf-8', newline='\n').write(s)

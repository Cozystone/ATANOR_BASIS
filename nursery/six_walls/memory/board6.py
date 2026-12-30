import io, os, time
F = 'D:/ATANOR-experiments/world-first/core/next/papers/walls/board.md'; s = open(F, encoding='utf-8').read(); a = s.index('## 6 배우는 법'); b = s.index('\n## ', a + 5)
new = open('WORK/memory_seat/board6.txt', encoding='utf-8').read().strip() + '\n'
t = open(F, encoding='utf-8').read(); assert t == s; open(F + '.mem', 'w', encoding='utf-8', newline='\n').write(s[:a] + new + s[b:]); os.replace(F + '.mem', F); print('board: section 6 written,', len(new), 'letters; the rest', len(s) - (b - a), 'unchanged')

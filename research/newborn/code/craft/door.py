"""the Windows side of world.py"""
import socket,numpy as np,time
DOINGS='noop left right up down do sleep place_stone place_table place_furnace place_plant make_wood_pickaxe make_stone_pickaxe make_iron_pickaxe make_wood_sword make_stone_sword make_iron_sword rest descend ascend make_diamond_pickaxe make_diamond_sword make_iron_armour make_diamond_armour shoot_arrow make_arrow cast_fireball cast_iceball place_torch drink_red drink_green drink_blue drink_pink drink_cyan drink_yellow read_book enchant_sword enchant_armour make_torch level_up_dex level_up_str level_up_int enchant_bow'.split()
OURS='health food drink energy level asleep light age wood stone coal iron diamond sapling pickaxe sword torches y x'.split()
class Door:
    def __init__(s,port,wait=180):
        t=time.time()
        while True:
            try: s.c=socket.create_connection(('127.0.0.1',port),5); s.c.settimeout(120); s.N,s.h,s.w,s.k,s.H,s.W=np.frombuffer(s.get(24),np.int32).tolist(); break
            except (OSError,ConnectionError):
                if time.time()-t>wait: raise
                time.sleep(1)
        s.c.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1); s.now=s.read()
    def get(s,n):
        b=bytearray(n); v=memoryview(b); i=0
        while i<n:
            z=s.c.recv_into(v[i:])
            if not z: raise ConnectionError
            i+=z
        return b
    def read(s):
        p=np.frombuffer(s.get(s.N*s.h*s.w*3),np.uint8).reshape(s.N,s.h,s.w,3); d=np.frombuffer(s.get(s.N),np.uint8); o=np.frombuffer(s.get(4*s.N*s.k),np.float32).reshape(s.N,s.k); s.big=np.frombuffer(s.get(s.H*s.W*3),np.uint8).reshape(s.H,s.W,3) if s.H else None; return p,d,o
    def do(s,a): s.c.sendall(np.asarray(a,np.int32).tobytes()); s.now=s.read(); return s.now

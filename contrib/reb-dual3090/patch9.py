p='src/terminal/serve/server.py'; t=open(p,encoding='utf-8').read()
a='''        path = source[7:] if source.startswith("file://") else source
'''
b='''        path = source[7:] if source.startswith("file://") else source
        if source.startswith("file://"):
            # reb-dual3090: file:///C:/x.png (pathlib's as_uri(), Hermes) arrives as "/C:/x.png", and %20 etc. are URL escapes
            from urllib.parse import unquote
            path = unquote(path)
            if re.match(r"^/[A-Za-z]:[/\\\\]", path):
                path = path[1:]
'''
assert t.count(a)==1; t=t.replace(a,b,1); open(p,'w',encoding='utf-8',newline='').write(t); print('ok')

import requests, glob

url = 'http://localhost:5000/predict'
imgs = glob.glob('data/train/images/*')
if imgs:
    f = imgs[0]
    print('posting', f)
    resp = requests.post(url, files={'image': open(f,'rb')})
    print('status', resp.status_code)
    print('json:', resp.json())
else:
    print('no images found')

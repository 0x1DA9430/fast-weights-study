from pathlib import Path
import sys,json,hashlib
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent))
from dataset import generate
def data():return [generate(task,s) for s in range(6201,6209) for task in ['match']]
if __name__=='__main__':(home/'cases.json').write_text(json.dumps(data()))

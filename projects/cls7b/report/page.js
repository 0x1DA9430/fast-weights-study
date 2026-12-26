const toc = document.querySelector('.toc')
const bar = document.querySelector('.progress')
const links = [...toc.querySelectorAll('nav a')]
const targets = links.map(link=>document.getElementById(link.hash.slice(1)))
function track() {
  let percent = scrollY / Math.max(1,document.documentElement.scrollHeight-innerHeight)
  bar.style.transform='scaleX('+Math.min(1,Math.max(percent,0))+')'
  let i=targets.findLastIndex(t=>t.getBoundingClientRect().top<=Math.min(200,innerHeight*.35))
  links.forEach((link,k)=>{if(k===Math.max(0,i))link.setAttribute('aria-current','location')
  else link.removeAttribute('aria-current')})
}
document.addEventListener('click',event=>{
  if(!toc.contains(event.target)||event.target.closest('nav a'))toc.open=false
})
document.addEventListener('keydown',event=>{
 if(event.key==='Escape'&&toc.open){toc.open=false;toc.querySelector('summary').focus()}
})
toc.addEventListener('focusout',()=>setTimeout(()=>{if(!toc.contains(document.activeElement))toc.open=false},0))
addEventListener('scroll',track,{passive:true})
addEventListener('resize',track)
const notes=[...document.querySelectorAll('.more')]
notes.forEach(n=>n.addEventListener('toggle',track))
let collapsed=[]
addEventListener('beforeprint',()=>{
 collapsed=notes.filter(n=>!n.open)
 collapsed.forEach(n=>n.open=true)
})
addEventListener('afterprint',()=>{collapsed.forEach(n=>n.open=false)})
document.querySelector('#print').onclick=()=>print()
track()

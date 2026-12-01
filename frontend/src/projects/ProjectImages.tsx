import {useRef, useState} from 'react'

const marker = /(!\[图片\]\(project-image:[a-f0-9]{32}\))/g
const imageId = (part:string) => /^!\[图片\]\(project-image:([a-f0-9]{32})\)$/.exec(part)?.[1]

export function ProjectText({project,text,remove}:{project:string;text:string;remove?:(offset:number,length:number)=>void}) {
  let offset = 0
  return <span style={{whiteSpace:'pre-wrap'}}>{text.split(marker).map((part,index)=>{
    const id=imageId(part), start=offset
    offset+=part.length
    return id ? <span key={index} style={{display:'block'}}><img loading="lazy" alt="项目图片（若无法显示，请检查项目图片目录）" style={{maxWidth:'100%',maxHeight:320}} src={'/api/project-images/'+project+'/'+id}/>
      {remove && <button type="button" onClick={()=>remove(start,part.length)}>移除插图</button>}</span> : part
  })}</span>
}

export function ImageEditor({project,value,update,pending}:{project:string;value:string;update:(s:string)=>void;pending:(delta:number)=>void}) {
  const input=useRef<HTMLTextAreaElement>(null)
  const [busy,setBusy]=useState(false), [message,setMessage]=useState('')
  async function insert(file:File) {
    if (busy || !input.current) return
    const {selectionStart:start,selectionEnd:end}=input.current
    setBusy(true);pending(1)
    try {
      const res=await fetch('/api/project-images/'+project,{method:'POST',body:file})
      const data=await res.json()
      if(!res.ok) throw new Error(data.error)
      update(value.slice(0,start)+'![图片](project-image:'+data.id+')'+value.slice(end))
      setMessage('保存目录：'+data.folder)
    } catch(e) {setMessage((e as Error).message)}
    finally {setBusy(false);pending(-1)}
  }
  return <div><textarea ref={input} rows={3} value={value} readOnly={busy} onChange={e=>update(e.target.value)} onPaste={e=>{
    const file=Array.from(e.clipboardData.files).find(f=>f.type.startsWith('image/'))
    if(file){e.preventDefault();void insert(file)}
  }}/>
    <label>插入图片<input type="file" disabled={busy} accept="image/png,image/jpeg,image/webp" onChange={e=>{const file=e.target.files?.[0];e.target.value='';if(file)void insert(file)}}/></label>
    <small role="status">{busy?'正在保存图片…':message}</small>
    {value.includes('](project-image:') && <ProjectText project={project} text={value} remove={busy?undefined:(start,length)=>update(value.slice(0,start)+value.slice(start+length))}/>}
  </div>
}

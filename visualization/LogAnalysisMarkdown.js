// Small dependency-free Markdown renderer. Untrusted output never becomes innerHTML.
(() => {
  const node=(tag,text)=>{const value=document.createElement(tag);if(text!==undefined)value.textContent=text;return value;};
  const vocabulary=window.logAnalysisVocabulary||{terms:{},sources:{}};
  const escaped=value=>value.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
  const keys=Object.keys(vocabulary.terms).sort((a,b)=>b.length-a.length);
  const termPattern=keys.length?new RegExp('\\b(?:'+keys.map(escaped).join('|')+')\\b','g'):null;
  const digits=value=>value.replace(/^0+(?=\d)/,'');
  const translate=text=>{
    text=text.replace(/\b([zh])(\d+)_(\d+)(?:_[A-Za-z0-9_]+)?\b/g,(_all,role,layer,neuron)=>
      `L${digits(layer)}:N${digits(neuron)} (${role} · ${role==='z'?'ReLU 적용 전':'ReLU 출력'})`);
    text=text.replace(/\bsimplex-(\d+)\b/g,(_all,id)=>`Simplex 호출 ID ${digits(id)}`);
    return termPattern?text.replace(termPattern,term=>vocabulary.terms[term]):text;
  };
  window.formatLogAnalysisText=source=>{
    // Preserve source references for audit matching and URLs for link safety.
    const text=String(source||''),parts=[];
    const protectedPattern=/\[(?:run|compare):[^\]\n]+\]|\[[^\]\n]+\]\([^\s)]+\)|https?:\/\/[^\s)]+|\$\$[^$]+\$\$|\$[^$\n]+\$|\\\([^\n]*?\\\)|\\\[[\s\S]*?\\\]/g;
    let offset=0;
    for(const match of text.matchAll(protectedPattern)){
      parts.push(translate(text.slice(offset,match.index)),match[0]);offset=match.index+match[0].length;
    }
    parts.push(translate(text.slice(offset)));return parts.join('');
  };
  const mathCommands={max:'max',min:'min',le:'≤',leq:'≤',ge:'≥',geq:'≥',ne:'≠',neq:'≠',
    approx:'≈',sim:'∼',cdot:'·',times:'×',pm:'±',infty:'∞',epsilon:'ε',varepsilon:'ε',alpha:'α',beta:'β',
    delta:'δ',sum:'∑',left:'',right:'',quad:' ',qquad:' '};
  function math(source,display=false){
    const result=node(display?'div':'span');result.className=display?'llm-math llm-math-display':'llm-math';
    const value=source.trim().replace(/\\([A-Za-z]+|[,;! ])/g,(all,command)=>
      Object.hasOwn(mathCommands,command)?mathCommands[command]:command==='!'?'':/^[,; ]$/.test(command)?' ':all);
    let offset=0;
    for(const match of value.matchAll(/([_^])(?:\{([^{}]+)\}|([\p{L}\p{N}∞]))/gu)){
      result.append(value.slice(offset,match.index),node(match[1]==='_'?'sub':'sup',match[2]||match[3]));
      offset=match.index+match[0].length;
    }
    result.append(value.slice(offset));return result;
  }
  const readableText=text=>text.replace(/&(?:nbsp|#160|#32|#x(?:a0|20));/gi,' ').replace(/\\sim(?![A-Za-z])/g,mathCommands.sim);
  const exactNeuron=/^L\d+\s*:?\s*N\d+$/i;
  const proseToken=/\bL(?<layer>\d+)\s*:?\s*N(?<neuron>\d+)\b|\b(?<variable>[XY]_\d+)\s*(?<operator><=|>=|≤|≥|=)\s*(?<value>[+−-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[Ee][+-]?\d+)?)|\b(?<verdict>COUNTEREXAMPLE)\b|(?<![\d.])(?<count>\d+(?:개|단계|라운드|번째|회|번|행|건))|(?<![\d.])(?<seconds>\d+\.\d+)\s*초|\b(?<reluVariable>[zh])\b/gi;
  const plainStates=new Set(['SAT','UNSAT','UNKNOWN','VERIFIED','CONFLICT','ERROR','TIMEOUT','RUNNING',
    'CANCELLED','STABLE','ACTIVE','INACTIVE','THEORY_SAT','THEORY_CONFLICT','BOOLEAN_UNSAT','LP_UNSAT',
    ...['THEORY_CONFLICT','BOOLEAN_UNSAT','LP_UNSAT'].map(key=>vocabulary.terms[key]).filter(Boolean)]);
  const plainSymbol=/^(?:[+−±×÷*/<>=≤≥≠∼~→←-]|<=|>=|==|!=|->)$/;
  const stripReferenceHeading=text=>text.replace(/\s*(?:\*\*참고\s*[:：]\*\*|\*\*참고\*\*\s*[:：]|참고\s*[:：])(?=\s*\[(?:run|compare):)/g,' ');
  const referencesOnly=text=>/^\s*(?:\[(?:run|compare):[^\]\n]+\]\s*[,·]?\s*)+$/.test(stripReferenceHeading(text));
  function inline(root,source,depth=0,references){
    if(depth>6){root.append(document.createTextNode(source));return;}
    source=stripReferenceHeading(source);
    const pattern=/(`{1,2})([^`\n]{0,4096}?)\1|\*\*([^\n]+?)\*\*|__([^\n]+?)__|\*([^*\n]+?)\*|\[([^\]\n]+)\]\(([^\s)]+)\)|\[((?:run|compare):[^\]\n]+)\]|\$([^$\n]+?)\$|\\\(([^\n]*?)\\\)/g;
    let offset=0;
    for(const match of source.matchAll(pattern)){
      root.append(readableText(source.slice(offset,match.index)));
      if(match[1]){
        const code=match[2], value=code.trim();
        const assignment=value.match(/^([zh])(\s*=\s*)([+−-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[Ee][+-]?\d+)?)$/i);
        if(assignment)root.append(node('strong',assignment[1]),assignment[2],node('code',assignment[3]));
        else if(/^[zh]$/i.test(value))root.append(node('strong',code));
        else if(plainStates.has(value)||plainSymbol.test(value)||exactNeuron.test(value)||
          /^(?:COUNTEREXAMPLE|\d+(?:개|단계|라운드|번째|회|번|행|건))$/.test(value))root.append(code);
        else root.append(node('code',code));
      }
      else if(match[3]||match[4]){const strong=node('strong');inline(strong,match[3]||match[4],depth+1,references);root.append(strong);}
      else if(match[5]){const em=node('em');inline(em,match[5],depth+1,references);root.append(em);}
      else if(match[6]){
        let url=null;try{const candidate=new URL(match[7]);if(['http:','https:'].includes(candidate.protocol))url=candidate;}catch(_error){}
        if(url){const link=node('a',match[6]);link.href=url.href;link.target='_blank';link.rel='noopener noreferrer';root.append(link);}
        else root.append(document.createTextNode(match[0]));
      }else if(match[8])references.add(match[8]);
      else root.append(math(match[9]??match[10]));
      offset=match.index+match[0].length;
    }
    root.append(readableText(source.slice(offset)));
  }
  window.formatLogAnalysisCitationLabel=target=>{
    if(target.topic==='mechanisms'){
      const role=target.role||String(target.variable||'').match(/^([zh])\d+_/)?.[1];
      const label=role==='z'?'z (입력)':role==='h'?'h (출력)':'';
      return [target.label,label].filter(Boolean).join(' · ');
    }
    const location=target.topic==='tree'?target.phase:target.round==null?'':`R${target.round}`;
    if(target.topic==='dpll'){
      const seconds=Number.isFinite(target.seconds)?`${Number(target.seconds.toPrecision(4))}초`:'';
      return [target.label,location,target.result,seconds].filter(Boolean).join(' · ');
    }
    if(target.topic==='relu'){
      const neuron=target.layer!=null&&target.neuron!=null?`L${target.layer}:N${target.neuron}`:'';
      return [target.label,neuron,target.split==null?'':`#${target.split}`].filter(Boolean).join(' · ');
    }
    return [target.label,location,target.call==null?'':`호출 ${target.call}`].filter(Boolean).join(' · ');
  };
  function addCitationLink(tag,entry,group){
    const {reference,index,target,key}=entry;
    tag.type='button';
    tag.dataset.citationRef=reference;tag.dataset.citationIndex=index;
    tag.dataset.citationKey=key;tag.dataset.citationGroup=group;
    if(tag.classList.contains('llm-inline-reference')){
      tag.setAttribute('aria-label',tag.textContent+' 근거 열기 · '+window.formatLogAnalysisCitationLabel(target));
    }
  }
  function closeTo(actual,literal){
    if(!Number.isFinite(actual))return false;
    const text=literal.replace('−','-'), expected=Number(text);
    if(!Number.isFinite(expected))return false;
    const [mantissa,exponent='0']=text.toLowerCase().split('e');
    const decimals=mantissa.split('.')[1]?.length;
    const tolerance=decimals?0.5*10**(Number(exponent)-decimals):0;
    return Math.abs(actual-expected)<=tolerance+Number.EPSILON*Math.max(1,Math.abs(actual))*4;
  }
  function matchingDetail(tokens,entries){
    const {variable,operator,value,verdict,seconds}=tokens;
    const name=variable?.toUpperCase();
    const op=operator==='≤'?'<=':operator==='≥'?'>=':operator;
    const matches=entries.filter(({target})=>{
      if(name&&op==='=')return closeTo(target.values?.[name],value);
      if(name)return target.conditions?.some(([alias,comparison,limit])=>name===alias&&op===comparison&&closeTo(limit,value));
      if(verdict)return Boolean(target.values);
      if(seconds)return closeTo(target.seconds,seconds);
      return false;
    });
    const unique=new Map(matches.map(entry=>[entry.key,entry]));
    return unique.size===1?unique.values().next().value:null;
  }
  function linkEvidence(content,entries,sectionEntries,context){
    const byNeuron=new Map();
    for(const entry of entries){
      const {target,key}=entry;
      if(!['tree','mechanisms','relu'].includes(target.topic))continue;
      // Saved reports may only carry the old human-readable location.
      const legacy=target.layer==null||target.neuron==null?target.label?.match(/\bL(\d+)\s+N(\d+)\b/):null;
      const layer=target.layer??legacy?.[1], neuron=target.neuron??legacy?.[2];
      if(layer==null||neuron==null)continue;
      const id='L'+digits(String(layer))+':N'+digits(String(neuron));
      if(!byNeuron.has(id))byNeuron.set(id,new Map());
      byNeuron.get(id).set(key,entry);
    }
    const text=content.textContent;
    if(text.search(proseToken)<0)return;
    const walker=document.createTreeWalker(content,NodeFilter.SHOW_TEXT);
    const edits=[];
    let blockOffset=0;
    while(walker.nextNode()){
      const original=walker.currentNode, value=original.data, start=blockOffset;
      blockOffset+=value.length;
      if(original.parentElement.closest('a,button,pre,.llm-math'))continue;
      const inCode=original.parentElement.closest('code');
      let fragment, offset=0;
      for(const match of value.matchAll(proseToken)){
        const tokens=match.groups, label=match[0];
        let tag, entry, detail;
        if(tokens.layer!=null){
          const id='L'+digits(tokens.layer)+':N'+digits(tokens.neuron);
          const end=start+match.index+label.length, suffix=text.slice(end,end+32);
          const qualifier=suffix.match(/^\s*(?:\(\s*([zh])\b|(?:의\s*)?(입력|출력)(?=\s|$))/i);
          const role=qualifier?.[1]?.toLowerCase()||(qualifier?.[2]==='입력'?'z':qualifier?.[2]==='출력'?'h':null);
          const choices=[...(byNeuron.get(id)?.values()||[])].filter(({target})=>!role||target.topic==='mechanisms'&&
            (target.role||target.variable?.match(/^([zh])\d+_/)?.[1])===role);
          if(choices.length===1)entry=choices[0];
          if(!choices.length&&!role){
            const sources=entries.length?entries:/^\s*(?:에서|의)?\s*[zh]\s*=/.test(suffix)?sectionEntries:[];
            const witness=sources.filter(({target})=>target.neurons?.[id]);
            if(witness.length===1){entry=witness[0];detail=id;}
          }
          if(inCode&&!entry)continue;
          tag=node(entry?'button':'span',label);tag.className='llm-neuron-token';
        }else if(tokens.count||tokens.reluVariable){
          if(original.parentElement.closest('strong,code'))continue;
          tag=node('strong',label);
        }else{
          entry=matchingDetail(tokens,entries)||matchingDetail(tokens,sectionEntries);
          if(!entry&&tokens.variable)entry=matchingDetail(tokens,context.allEntries);
          if(entry){tag=node('button',label);tag.className='llm-neuron-token';detail=tokens.variable?.toUpperCase();}
          else if(!inCode&&(tokens.verdict||tokens.seconds))tag=node('code',label);
          else continue;
        }
        if(entry){
          tag.classList.add('llm-inline-reference');
          if(detail)tag.dataset.citationDetail=detail;
          addCitationLink(tag,entry,context.group);
          if(!context.pending.has(entry.key))context.pending.set(entry.key,entry);
          if(inCode?.textContent===label)inCode.classList.add('llm-code-with-link');
        }
        fragment??=document.createDocumentFragment();
        fragment.append(value.slice(offset,match.index),tag);
        offset=match.index+label.length;
      }
      if(fragment){fragment.append(value.slice(offset));edits.push([original,fragment]);}
    }
    for(const [original,fragment] of edits)original.replaceWith(fragment);
  }
  function citationEntries(references,targets){
    const entries=[];
    for(const reference of references){
      const choices=Object.hasOwn(targets,reference)?targets[reference]:[];
      choices.forEach((target,index)=>{
        if(target.topic==='mechanisms'&&!target.item)return;
        if(target.topic==='tree'&&!target.phase)return;
        if(target.topic==='dpll'&&!target.result&&!Number.isFinite(target.seconds))return;
        const identity=target.branchId||target.callId||target.splitId||[target.line,target.item??null];
        entries.push({reference,index,target,key:JSON.stringify([target.topic,identity])});
      });
    }
    return entries;
  }
  function collectReferences(content,references,{targets,pending,contents}){
    const entries=citationEntries(references,targets);
    contents.push({content,entries});
    for(const entry of entries)if(!pending.has(entry.key))pending.set(entry.key,entry);
  }
  function appendReferences(root,context){
    const {pending,contents}=context;
    const section=[...pending.values()];
    for(const {content,entries:local} of contents)linkEvidence(content,local,section,context);
    const entries=[...pending.values()];
    contents.length=0;
    pending.clear();
    if(!entries.length){context.group++;return;}
    const footer=node('div','참고: ');footer.className='llm-references';
    const shown=new Set(), counts=new Map();
    for(const {target} of entries){
      const label=window.formatLogAnalysisCitationLabel(target);
      counts.set(label,(counts.get(label)||0)+1);
    }
    for(const entry of entries){
      const {target}=entry;
      let label=window.formatLogAnalysisCitationLabel(target);
      if(counts.get(label)>1&&target.topic==='mechanisms'&&Array.isArray(target.after)){
        label+=` · [${target.after[0]??'−∞'}, ${target.after[1]??'+∞'}]`;
      }
      if(shown.has(label))continue;
      shown.add(label);
      const chip=node('button',label);chip.className='llm-citation';
      addCitationLink(chip,entry,context.group);
      footer.append(chip);
    }
    context.group++;
    root.append(footer);
  }
  function cells(line){
    line=line.trim().replace(/^\|/,'').replace(/\|$/,'');
    const values=[];let current='',quoted=false;
    for(let i=0;i<line.length;i++){
      const char=line[i];
      if(char==='\\' && line[i+1]==='|'){current+='|';i++;}
      else if(char==='`'){quoted=!quoted;current+=char;}
      else if(char==='|'&&!quoted){values.push(current.trim());current='';}
      else current+=char;
    }
    values.push(current.trim());return values;
  }
  const rule=line=>/^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line);
  const list=line=>line.match(/^(\s*)([-+*]|\d+[.)])\s+(.+)$/);
  const table=(lines,i)=>i+1<lines.length && lines[i].includes('|') &&
    cells(lines[i+1]).length===cells(lines[i]).length && cells(lines[i+1]).every(v=>/^:?-{3,}:?$/.test(v));
  function blocks(root,source,context,depth=0){
    if(depth>12){root.append(node('p',source));return;}
    const lines=source.replace(/\r\n?/g,'\n').split('\n');let i=0,sectionLevel=null;
    const displayMath=line=>line.trim().match(/^(\$\$|\\\[)(.*)$/);
    const special=index=>/^(?:\s{0,3}#{1,6}\s|\s*```|\s*~~~|\s*>)/.test(lines[index]) || displayMath(lines[index]) || rule(lines[index]) || list(lines[index]) || table(lines,index);
    while(i<lines.length){
      if(!lines[i].trim()){i++;continue;}
      const formula=displayMath(lines[i]);
      if(formula){
        const end=formula[1]==='$$'?'$$':'\\]', parts=[formula[2].trim()];let j=i+1;
        while(!parts.at(-1).endsWith(end) && j<lines.length && lines[j].trim())parts.push(lines[j++].trim());
        if(parts.at(-1).endsWith(end)){
          parts[parts.length-1]=parts.at(-1).slice(0,-end.length);
          root.append(math(parts.join(' '),true));i=j;continue;
        }
      }
      const fence=lines[i].match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);
      if(fence){
        const text=[],mark=fence[1][0],length=fence[1].length,language=fence[2].trim().split(/\s/)[0];i++;
        while(i<lines.length && !(new RegExp('^\\s{0,3}'+mark+'{'+length+',}\\s*$')).test(lines[i]))text.push(lines[i++]);
        if(i<lines.length)i++;
        const group=node('div');group.className='llm-code-block';
        if(language){const label=node('div',language.slice(0,40));label.className='llm-code-language';group.append(label);}
        const pre=node('pre'),code=node('code',text.join('\n'));pre.append(code);group.append(pre);root.append(group);continue;
      }
      const heading=lines[i].match(/^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
      if(heading){
        const level=heading[1].length;
        if(depth===0&&(sectionLevel===null||level<=sectionLevel)){
          appendReferences(root,context);
          // The opening summary is separate from the first numbered section.
          sectionLevel=heading[2].trim()==='결과 요약'?null:level;
        }
        const h=node('h'+level),refs=new Set();inline(h,heading[2],0,refs);collectReferences(h,refs,context);root.append(h);i++;continue;
      }
      if(rule(lines[i])){root.append(node('hr'));i++;continue;}
      if(/^\s*>/.test(lines[i])){
        const text=[];while(i<lines.length && /^\s*>/.test(lines[i]))text.push(lines[i++].replace(/^\s*>\s?/,''));
        const quote=node('blockquote');blocks(quote,text.join('\n'),context,depth+1);root.append(quote);continue;
      }
      if(table(lines,i)){
        const wrapper=node('div');wrapper.className='llm-table-wrap';wrapper.tabIndex=0;
        const grid=node('table'),head=node('thead'),body=node('tbody'),headers=cells(lines[i]),align=cells(lines[i+1]);
        const row=(values,tag)=>{const tr=node('tr');headers.forEach((_,j)=>{const cell=node(tag),refs=new Set();inline(cell,values[j]||'',0,refs);collectReferences(cell,refs,context);
          cell.style.textAlign=align[j].startsWith(':')&&align[j].endsWith(':')?'center':align[j].endsWith(':')?'right':'left';tr.append(cell);});return tr;};
        head.append(row(headers,'th'));i+=2;
        while(i<lines.length && lines[i].trim() && lines[i].includes('|'))body.append(row(cells(lines[i++]),'td'));
        grid.append(head,body);wrapper.append(grid);root.append(wrapper);continue;
      }
      const first=list(lines[i]);
      if(first){
        const indent=first[1].length,ordered=/\d/.test(first[2]),group=node(ordered?'ol':'ul');
        if(ordered)group.start=parseInt(first[2],10);
        while(i<lines.length){
          const item=list(lines[i]);if(!item || item[1].length!==indent || /\d/.test(item[2])!==ordered)break;
          const li=node('li'),text=node('span'),refs=new Set();inline(text,item[3],0,refs);collectReferences(text,refs,context);li.append(text);i++;
          const nested=[];
          while(i<lines.length){
            if(!lines[i].trim()){if(i+1<lines.length && /^\s/.test(lines[i+1])){nested.push('');i++;continue;}break;}
            const next=list(lines[i]);if(next && next[1].length<=indent)break;
            const spaces=lines[i].match(/^\s*/)[0].length;if(spaces<=indent)break;
            nested.push(lines[i].slice(Math.min(spaces,indent+2)));i++;
          }
          if(nested.length)blocks(li,nested.join('\n'),context,depth+1);
          group.append(li);
        }
        root.append(group);continue;
      }
      const text=[lines[i++]];
      while(i<lines.length && lines[i].trim() && !special(i))text.push(lines[i++]);
      // A standalone evidence line belongs to the preceding paragraph, even after a blank line.
      for(let next=i;next<lines.length;next++){
        if(!lines[next].trim())continue;
        if(!referencesOnly(lines[next]))break;
        text.push(lines[next]);i=next+1;
      }
      const p=node('p'),refs=new Set();text.forEach((line,j)=>{if(j&&!referencesOnly(line))p.append(document.createElement('br'));inline(p,line,0,refs);});collectReferences(p,refs,context);root.append(p);
    }
  }
  window.renderLogAnalysisMarkdown=(root,source,targets={})=>{
    targets??={};
    const fragment=document.createDocumentFragment(),context={targets,pending:new Map(),contents:[],group:0,
      allEntries:citationEntries(Object.keys(targets),targets)};
    blocks(fragment,window.formatLogAnalysisText(source),context);
    appendReferences(fragment,context);
    root.replaceChildren(fragment);
    root.citationTargets=targets;
  };
})();

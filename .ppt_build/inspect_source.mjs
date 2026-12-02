import fs from 'node:fs/promises';
import {FileBlob, PresentationFile} from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('C:/Users/rohan/Downloads/BRATS_MRF_MCMC_Presentation_redesigned.pptx'));
const out='C:/Users/rohan/Downloads/pr_project/.ppt_build/source'; await fs.mkdir(out,{recursive:true});
console.log('slides',p.slides.items.length);
console.log((await p.inspect({kind:'slide,textbox,table,chart',maxChars:50000})).ndjson);
for(let i=0;i<p.slides.items.length;i++){
 const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(`${out}/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await blob.arrayBuffer()));
}
const montage=await p.export({format:'webp',montage:true,scale:.35});
await fs.writeFile(`${out}/montage.webp`,new Uint8Array(await montage.arrayBuffer()));

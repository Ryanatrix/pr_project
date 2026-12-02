import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from 'file:///C:/Program%20Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import { pathToFileURL } from 'node:url';

const ROOT = 'C:/Users/rohan/Downloads/pr_project';
const OUT = path.join(ROOT, 'deliverables');
const PREVIEW = path.join(ROOT, '.ppt_build', 'previews');
await fs.mkdir(OUT, { recursive: true });
await fs.mkdir(PREVIEW, { recursive: true });
const ppt = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const C = { navy:'#12243A', ink:'#172B3A', teal:'#087E8B', gold:'#E6AA36', pale:'#F3F6F7', gray:'#5D6B75', line:'#D8E0E3', white:'#FFFFFF', red:'#B94C4C', green:'#277A60' };

function textbox(slide, text, x, y, w, h, size=22, color=C.ink, opts={}) {
  const s = slide.shapes.add({ geometry:'textbox', position:{left:x,top:y,width:w,height:h}, fill:'none', line:{style:'solid',fill:'none',width:0} });
  s.text = text;
  s.text.style = { fontSize:`${size}pt`, typeface:'Segoe UI', color, bold:!!opts.bold, verticalAlignment:'middle', wrap:true, ...opts.style };
  return s;
}
function rect(slide,x,y,w,h,fill,r=0) {
  return slide.shapes.add({ geometry:r?'roundRect':'rect', position:{left:x,top:y,width:w,height:h}, fill, line:{style:'solid',fill:'none',width:0}, ...(r?{borderRadius:'rounded-lg'}:{}) });
}
async function addImage(slide,file,x,y,w,h) {
  const bytes=await fs.readFile(file);
  const blob=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
  slide.images.add({ blob, contentType:'image/png', alt:path.basename(file), fit:'contain', position:{left:x,top:y,width:w,height:h} });
}
function base(title, section='PROJECT PRESENTATION') {
  const s=ppt.slides.add(); s.background.fill=C.white;
  rect(s,0,0,1280,12,C.teal);
  textbox(s,section.toUpperCase(),64,32,450,24,11,C.teal,{bold:true});
  textbox(s,title,64,66,1140,58,30,C.navy,{bold:true});
  rect(s,64,132,1152,2,C.line);
  textbox(s,'22AIE301 · Probabilistic Reasoning',64,680,700,20,10,C.gray);
  textbox(s,String(ppt.slides.items.length).padStart(2,'0'),1160,676,56,24,11,C.gray,{bold:true});
  return s;
}
function note(s,t){s.speakerNotes.text=t;}
function bullets(s,items,x,y,w,lineH=52,size=20,color=C.ink){
  items.forEach((it,i)=>{rect(s,x,y+i*lineH+11,9,9,C.gold,4);textbox(s,it,x+24,y+i*lineH,w-24,lineH-3,size,color);});
}
function metric(s,x,y,value,label,accent=C.teal){
  rect(s,x,y,3,75,accent); textbox(s,value,x+16,y,190,38,27,C.navy,{bold:true}); textbox(s,label,x+16,y+40,210,32,13,C.gray);
}
function bar(s,x,y,label,a,b,max=.85){
  const bw=480; textbox(s,label,x,y,160,26,15,C.ink,{bold:true});
  textbox(s,a.toFixed(3),x+166,y-2,64,25,13,C.gray); rect(s,x+230,y+3,bw*a/max,12,'#B8C9D0',5);
  textbox(s,b.toFixed(3),x+166,y+26,64,25,13,C.teal,{bold:true}); rect(s,x+230,y+31,bw*b/max,12,C.teal,5);
}

// 1 Cover
{
 const s=ppt.slides.add();s.background.fill=C.navy;rect(s,0,0,14,720,C.teal);rect(s,64,76,90,6,C.gold);
 textbox(s,'PROBABILISTIC REASONING · TEAM 03',64,104,1000,32,15,'#A8D9DE',{bold:true});
 textbox(s,'Bayesian MRF Segmentation\nof Brain Tumours with MCMC',64,168,1080,150,38,C.white,{bold:true});
 textbox(s,'A probabilistic model for multimodal MRI',64,337,950,42,22,'#D4E0E5');
 textbox(s,'Rohan U  ·  Sreehari Sathyajith  ·  Swarna Sri Ashwika',64,478,1080,34,18,C.white,{bold:true});
 textbox(s,'22AIE301  |  Dr Nagesh Subanna  |  Amrita School of Computing, Bengaluru',64,524,1090,30,14,'#B9C8D0');
 textbox(s,'Rohan U — BL.SC.U4AIE24043\nSreehari Sathyajith — BL.SC.U4AIE24049\nSwarna Sri Ashwika — BL.SC.U4AIE24051',64,574,1000,72,13,'#B9C8D0');
 note(s,'Introduce the task as Bayesian segmentation using a spatial probabilistic model. Be precise: this project uses Gaussian mixture models fitted on training data and Gibbs sampling. It does not use neural networks or deep learning.');
}
// 2 task/data
{
 const s=base('Task: infer a tumour label at every brain voxel','PROBLEM & DATA');
 await addImage(s,path.join(ROOT,'results/figures/inspect_HG_0001.png'),64,158,570,430);
 textbox(s,'Four aligned MRI modalities',690,165,480,36,20,C.navy,{bold:true});
 bullets(s,['FLAIR · T1 · T1-contrast · T2','Expert classes: healthy, necrosis, edema, non-enhancing and enhancing tumour','Nested report regions: whole tumour, core and enhancing','Patient-level train / validation / test splits'],690,218,510,64,16);
 textbox(s,'Goal: combine tissue appearance with neighbourhood structure while retaining posterior uncertainty.',690,510,500,80,17,C.teal,{bold:true});
 note(s,'The figure illustrates the four input modalities and reference mask. BRATS modalities are spatially aligned. The model works on a fixed five-label setup and reports nested clinical regions.');
}
// 3 model
{
 const s=base('Posterior model: likelihood evidence + spatial prior','MODEL');
 textbox(s,'P(Z | Y) ∝ P(Y | Z) P(Z)',90,170,1080,56,32,C.navy,{bold:true,style:{alignment:'center'}});
 rect(s,95,258,500,172,C.pale,10);rect(s,650,258,500,172,'#E8F3F4',10);
 textbox(s,'Voxel likelihood',125,278,430,36,21,C.teal,{bold:true});
 textbox(s,'P(yᵢ | zᵢ = k) = Σₘ wₖₘ 𝒩(yᵢ; μₖₘ, Σₖₘ)',125,323,430,56,17,C.ink);
 textbox(s,'Four MRI intensities + local means from a 7-slice context window. Healthy class: 8 Gaussian components; each tumour class: 2.',125,381,430,42,14,C.gray);
 textbox(s,'Hierarchical Potts prior',680,278,430,36,21,C.teal,{bold:true});
 textbox(s,'P(Z) ∝ exp[ Σᵢⱼ βᵣ · 1(zᵢ ∼ zⱼ) ]',680,323,430,56,17,C.ink);
 textbox(s,'Neighbour agreement is weighted by region: βwhole = 1.0, βcore = 0.4, βenhancing = 0.',680,381,430,42,14,C.gray);
 textbox(s,'Gaussian mixtures are statistical distributions; their parameters are estimated from labelled training voxels.',96,496,1070,46,17,C.navy,{bold:true});
 note(s,'Explain that the model is probabilistic and mathematical, but also fitted to data: Gaussian mixture parameters are estimated with conventional statistical estimation. This is machine learning in the broad statistical sense, but there is no neural network or deep-learning model.');
}
// 4 inference
{
 const s=base('MCMC approximates the posterior over label maps','INFERENCE');
 const xs=[90,365,640,915], labels=['Compute local\nconditional','Sample labels\nwith Gibbs','Repeat after\nburn-in','Summarise\nposterior'];
 xs.forEach((x,i)=>{rect(s,x,212,220,110,i===3?'#E8F3F4':C.pale,12);textbox(s,labels[i],x+12,230,196,65,19,C.navy,{bold:true,style:{alignment:'center'}});if(i<3){rect(s,x+230,264,44,4,C.gold);}});
 bullets(s,['Checkerboard updates exploit conditional independence of non-neighbouring sites.','Four chains with dispersed starts assess mixing; posterior label frequencies give region probabilities.','R-hat and ESS describe chain agreement and effective sample count.'],120,390,990,64,18);
 textbox(s,'MCMC is the inference step — not the fitting step for the Gaussian mixture likelihood.',120,602,1040,35,18,C.teal,{bold:true});
 note(s,'The posterior is too large to enumerate for a real image. Gibbs sampling creates dependent label-map draws. We use ordinary Gibbs; the perfect-MCMC method from Awate et al. is not implemented.');
}
// 5 related papers
{
 const s=base('Research foundations and what we implemented','BACKGROUND');
 textbox(s,'Awate, Garg & Jena (2019)',85,178,490,34,20,C.teal,{bold:true});
 bullets(s,['MRF segmentation uncertainty','Perfect-MCMC approach for MRFs','Motivates posterior uncertainty and sampling diagnostics'],85,228,500,60,16);
 textbox(s,'Our implementation: standard checkerboard Gibbs, not their perfect sampler.',85,425,495,65,15,C.navy,{bold:true});
 rect(s,625,166,2,410,C.line);
 textbox(s,'Iglesias, Sabuncu & Van Leemput (2013)',665,178,520,34,20,C.teal,{bold:true});
 bullets(s,['Bayesian segmentation with Monte Carlo inference','Motivates propagating uncertainty through segmentation','Conjugate Gaussian parameter sampling explored as an extension'],665,228,520,60,16);
 textbox(s,'Our parameter-sampling evidence is exploratory; no improvement claim is made.',665,425,500,65,15,C.navy,{bold:true});
 textbox(s,'Menze et al. (2015) · BRATS multimodal benchmark',85,572,1080,32,15,C.gray,{bold:true});
 note(s,'References: Awate et al., Medical Image Analysis 55 (2019), doi:10.1016/j.media.2019.04.014; Iglesias et al., Medical Image Analysis 17(7) (2013), doi:10.1016/j.media.2013.04.005; Menze et al., IEEE TMI 34(10) (2015), doi:10.1109/TMI.2014.2377694.');
}
// 6 pipeline
{
 const s=base('End-to-end pipeline','IMPLEMENTATION');
 const steps=[['1','Patient split','10 train · 4 validation · 4 held-out test'],['2','Feature preparation','Robust normalisation + local 3D context'],['3','Fit class likelihoods','GMMs estimated from labelled training voxels'],['4','Posterior inference','Gibbs sampler with Potts / hierarchical prior'],['5','Evaluate & inspect','Dice · confusion · Brier · R-hat / ESS']];
 steps.forEach((r,i)=>{const y=166+i*88;rect(s,92,y,48,48,i===4?C.gold:C.teal,24);textbox(s,r[0],92,y+2,48,42,19,C.white,{bold:true,style:{alignment:'center'}});textbox(s,r[1],166,y,280,28,19,C.navy,{bold:true});textbox(s,r[2],455,y,685,34,16,C.gray);if(i<4)rect(s,114,y+51,3,35,C.line);});
 note(s,'Validation is for model selection. Test cases are kept apart and used only for the reported fixed-split comparison. The UI can also accept an uploaded aligned synthetic BRATS case.');
}
// 7 tuning
{
 const s=base('Validation tuning: context and mixture complexity matter','RESULTS · VALIDATION');
 textbox(s,'Four HG validation patients · no spatial prior',90,157,600,30,16,C.gray);
 bar(s,90,215,'M=1, T=1, context 0',.195,.193,.8);
 bar(s,90,300,'M=4, T=2, context 5',.501,.504,.8);
 bar(s,90,385,'M=8, T=2, context 7',.521,.524,.8);
 textbox(s,'Region-rule mean Dice',90,174,210,24,13,C.gray);textbox(s,'Argmax mean Dice',256,174,210,24,13,C.teal);
 metric(s,770,225,'0.673','M8 / T2 / context 7 · no spatial prior');
 metric(s,770,330,'0.701','after validation-selected hierarchical prior',C.gold);
 textbox(s,'Δ = +0.028 on the same validation cohort; selection makes this gain optimistic.',770,442,380,72,16,C.red,{bold:true});
 textbox(s,'Whole / core / enhancing Dice for the selected likelihood: 0.755 / 0.599 / 0.666',90,540,1060,36,17,C.navy,{bold:true});
 note(s,'The score is pooled at patient level across four validation patients. The beta parameters were selected on these patients, so the gain is not an unbiased estimate. The displayed likelihood tuning uses the region rule, while argmax average is also shown for context.');
}
// 8 beta study
{
 const s=base('Spatial smoothing helps validation, with region trade-offs','RESULTS · VALIDATION');
 textbox(s,'No prior',90,190,200,32,17,C.gray,{bold:true});
 textbox(s,'0.755 / 0.599 / 0.666',315,190,400,32,20,C.navy,{bold:true});
 textbox(s,'Whole · core · enhancing',315,224,400,22,12,C.gray);
 rect(s,90,274,1070,2,C.line);
 textbox(s,'Selected hier(1.0, 0.4, 0)',90,316,400,38,21,C.teal,{bold:true});
 textbox(s,'0.799 / 0.638 / 0.667',520,316,460,38,22,C.navy,{bold:true});
 textbox(s,'Mean region Dice: 0.701  (+0.028)',90,390,700,45,21,C.green,{bold:true});
 textbox(s,'Compared with no prior · four validation patients',90,442,700,28,14,C.gray);
 bullets(s,['Moderate smoothing improved whole and core Dice.','Enhancing Dice changed little; stronger smoothness can reduce small structures.','Small cohort and tuning on validation mean results need cautious interpretation.'],90,512,1040,49,16);
 note(s,'Beta search included Potts and hierarchical priors. The chosen hierarchical triple had highest validation region-rule mean in the grid. Do not describe validation gain as test performance.');
}
// 9 examples
{
 const s=base('Qualitative examples show both recovery and failure','RESULTS · HELD-OUT EXAMPLES');
 await addImage(s,path.join(ROOT,'results/figures/slice_HG_0015_z108_hier0.8_0.4_0.png'),64,162,545,370);
 await addImage(s,path.join(ROOT,'results/figures/slice_HG_0025_z123_hier0.8_0.4_0.png'),670,162,545,370);
 textbox(s,'HG/0015 · slice 108',85,544,500,30,17,C.navy,{bold:true});
 textbox(s,'Core 0.901 · enhancing 0.923 · whole recall 0.539',85,577,520,32,14,C.gray);
 textbox(s,'HG/0025 · slice 123',690,544,500,30,17,C.navy,{bold:true});
 textbox(s,'Poor overlap · whole recall 0.168',690,577,520,32,14,C.red,{bold:true});
 textbox(s,'These tumour-heavy slices are illustrative, not an unbiased test sample.',85,625,1070,26,14,C.gray);
 note(s,'Images are figures generated by the project. The selected slices were chosen for large tumours, so avoid claiming that they represent average performance. HG/0025 is a useful failure analysis.');
}
// 10 uncertainty
{
 const s=base('Uncertainty helps, but area intervals miss truth','RESULTS · CALIBRATION');
 await addImage(s,path.join(ROOT,'results/calibration/reliability_HG_validation.png'),70,160,630,425);
 textbox(s,'Four HG validation patients\n4 tumour-bearing slices each\nM8 · T2 · context 7\nhierarchical β = (1.0, 0.4, 0)',750,175,430,115,17,C.navy,{bold:true});
 textbox(s,'Brier · whole / core / enhancing',750,314,410,24,13,C.gray,{bold:true});
 textbox(s,'0.024 / 0.017 / 0.010',750,338,420,35,20,C.navy,{bold:true});
 textbox(s,'Brier skill vs prevalence baseline',750,391,410,24,13,C.gray,{bold:true});
 textbox(s,'+0.684 / +0.607 / +0.602',750,415,420,35,20,C.teal,{bold:true});
 textbox(s,'95% area interval coverage: 0/4 in every region. Whole-area worst R-hat 1.115; intervals are confidently wrong on these cases.',750,485,430,96,15,C.red,{bold:true});
 note(s,'Corrected calibration rerun matches the selected M8 model. Brier skill compares to a patient-specific prevalence baseline; positive skill does not mean perfect calibration. ECE is pooled across spatially dependent pixels. Area credible intervals missed the expert area for every validation patient and region.');
}
// 11 cv
{
 const s=base('Full-volume 2D/3D cross-validation remains a pilot','RESULTS · CROSS-VALIDATION');
 textbox(s,'HG reduced cohort · 12 patients · five folds',90,160,600,32,17,C.gray);
 const rows=[['2D','0.649','0.578','0.613'],['3D','0.658','0.587','0.622'],['3D − 2D','+0.008','+0.010','+0.009']];
 const headers=['Geometry','Whole','Core','Enhancing']; const x=[90,380,600,820];
 headers.forEach((h,i)=>textbox(s,h,x[i],225,i?180:240,35,16,C.teal,{bold:true}));
 rows.forEach((r,j)=>r.forEach((v,i)=>textbox(s,v,x[i],274+j*58,i?180:240,38,j===2?18:19,j===2?C.teal:C.navy,{bold:j===2||i===0})));
 rect(s,90,453,650,2,C.line);
 metric(s,90,486,'5.107','worst area R-hat');metric(s,365,486,'7','minimum ESS');
 textbox(s,'Only 40 retained sweeps in the broad pilot. The small Dice differences do not establish that 3D is better.',765,488,390,112,17,C.red,{bold:true});
 note(s,'Five-fold splits exist for the 12-patient reduced HG cohort; eight patients had already been used in tuning or test evaluation and were excluded. Chains were only 2 × (20 burn-in + 40 retained), with poor diagnostics. Treat all means as descriptive pilot results, not final performance estimates.');
}
// 12 UI
{
 const s=base('Interactive UI for inspection and synthetic-case upload','DELIVERY');
 textbox(s,'The desktop app supports:',90,175,420,35,21,C.navy,{bold:true});
 bullets(s,['Choose an evaluation patient or upload your own aligned case.','Upload FLAIR, T1, T1-contrast and T2 MetaImage volumes (.mha / .mhd).','Optionally upload an expert label volume to calculate Dice.','Choose normalisation, mixture counts, context, beta and MCMC settings.','View modality slices, predicted regions, tumour probability and entropy.'],90,230,530,61,16);
 rect(s,680,178,450,310,C.pale,12);
 textbox(s,'UPLOAD → VALIDATE → SEGMENT',715,210,380,34,17,C.teal,{bold:true});
 textbox(s,'The UI checks dimensions and image geometry before inference. Without labels, it reports predictions and uncertainty; Dice is shown only when labels are supplied.',715,270,380,150,18,C.ink);
 textbox(s,'Models still train on the project training split; uploads are inference cases.',90,582,1050,38,17,C.gray,{bold:true});
 note(s,'The upload UI expects four registered 3D MetaImage files in order FLAIR, T1, T1C, T2. Labels are optional, must be aligned, and must use the project’s integer labels 0 through 4. The app uses the trained class model fit from the supplied project’s training patients.');
}
// 13 limits/conclusion
{
 const s=base('What the evidence supports — and what it does not','CONCLUSION');
 textbox(s,'Supported',95,178,430,35,21,C.teal,{bold:true});
 bullets(s,['Local context and class mixtures improved validation results over a single-Gaussian baseline.','Hierarchical spatial smoothing raised validation mean Dice by 0.028.','Posterior uncertainty highlights ambiguous pixels and model mismatch.'],95,232,490,64,16);
 textbox(s,'Still limited',680,178,430,35,21,C.gold,{bold:true});
 bullets(s,['Few patients; patient performance varies sharply.','Tumour area is often underestimated; intervals miss expert areas.','3D CV and parameter-sampling pilots have not established convergence or a reliable advantage.'],680,232,500,64,16);
 rect(s,95,483,1075,2,C.line);
 textbox(s,'Next: improve mixing, evaluate synthetic known-truth cases, and run broader patient-level validation.',95,525,1070,58,20,C.navy,{bold:true});
 note(s,'Close by distinguishing promising validation changes from robust conclusions. The key limitations are cohort size, under-segmentation, poorly calibrated area intervals, and inadequate MCMC convergence in the full-volume pilot.');
}
// 14 references
{
 const s=base('References','SOURCES');
 const refs=[
  'Awate, S. P., Garg, S., & Jena, R. (2019). Estimating uncertainty in MRF-based image segmentation: a perfect-MCMC approach. Medical Image Analysis, 55, 181–196. https://doi.org/10.1016/j.media.2019.04.014',
  'Iglesias, J. E., Sabuncu, M. R., & Van Leemput, K. (2013). Improved inference in Bayesian segmentation using Monte Carlo sampling: application to hippocampal subfield volumetry. Medical Image Analysis, 17(7), 766–778. https://doi.org/10.1016/j.media.2013.04.005',
  'Menze, B. H., et al. (2015). The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS). IEEE Transactions on Medical Imaging, 34(10), 1993–2024. https://doi.org/10.1109/TMI.2014.2377694'
 ];
 refs.forEach((r,i)=>{textbox(s,`${i+1}.`,88,177+i*132,42,38,18,C.teal,{bold:true});textbox(s,r,142,177+i*132,1030,100,16,C.ink);});
 textbox(s,'All project metrics shown here are from the project’s recorded validation, held-out examples and pilot outputs.',90,594,1090,34,14,C.gray);
 note(s,'These are the papers cited in the project report and presentation.');
}

async function writeBlob(file,blob){await fs.writeFile(file,new Uint8Array(await blob.arrayBuffer()));}
for(let i=0;i<ppt.slides.items.length;i++){
 const png=await ppt.export({slide:ppt.slides.items[i],format:'png',scale:1});
 await writeBlob(path.join(PREVIEW,`slide-${String(i+1).padStart(2,'0')}.png`),png);
}
const staging=path.join(ROOT,'.ppt_build','candidate.pptx');
await (await PresentationFile.exportPptx(ppt)).save(staging);
const {finalizePresentation}=await import(pathToFileURL('C:/Users/rohan/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools/artifact_tool_utils.mjs').href);
await finalizePresentation({workspaceDir:ROOT,candidatePath:staging,finalPath:path.join(OUT,'BRATS_MRF_MCMC_Presentation.pptx'),pythonExecutable:'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe',integrityValidatorPath:'C:/Users/rohan/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:'C:/Users/rohan/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit'],explicitTotalSlideCount:14,requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[],fontPolicy:{basis:'design',families:['Segoe UI']},verifyArtifactToolImport:true,receiptPath:path.join(ROOT,'.ppt_build','validation.json')});
console.log(`Wrote ${path.join(OUT,'BRATS_MRF_MCMC_Presentation.pptx')}`);

(() => {
  const fileInput = document.getElementById('file-upload');
  const previewContainer = document.getElementById('preview-container');
  const cameraBtn = document.getElementById('camera-btn');
  const cameraStream = document.getElementById('camera-stream');
  const captureBtn = document.getElementById('capture-btn');
  let mediaStream = null;

  function clearPreview(){ previewContainer.innerHTML=''; }

  function showImagePreview(fileOrBlob, sourceType='file'){
    clearPreview();
    const img = document.createElement('img');
    img.id='preview-image';
    img.alt = sourceType==='camera'?'Live captured photo':'Uploaded photo';
    img.src=URL.createObjectURL(fileOrBlob);
    img.onload=()=>URL.revokeObjectURL(img.src);
    previewContainer.appendChild(img);
  }

  fileInput.addEventListener('change', e=>{
    if(!e.target.files.length) return;
    const file = e.target.files[0];
    if(!file.type.startsWith('image/')){ alert('Upload a valid image'); e.target.value=null; return; }
    stopCamera(); showImagePreview(file);
  });

  cameraBtn.addEventListener('click', async()=>{
    if(mediaStream){ stopCamera(); return; }
    try{
      mediaStream = await navigator.mediaDevices.getUserMedia({video:{facingMode:"environment"}, audio:false});
      cameraStream.srcObject = mediaStream; cameraStream.style.display='block';
      captureBtn.style.display='inline-block'; cameraBtn.textContent='Close Camera'; clearPreview();
    }catch(err){ alert('Unable to access camera: '+err.message); }
  });

  captureBtn.addEventListener('click', ()=>{
    if(!mediaStream) return;
    const videoTrack = mediaStream.getVideoTracks()[0];
    const imageCapture = new ImageCapture(videoTrack);
    imageCapture.takePhoto().then(blob=>{ showImagePreview(blob,'camera'); stopCamera(); })
    .catch(()=>{ 
      const canvas=document.createElement('canvas'); canvas.width=cameraStream.videoWidth; canvas.height=cameraStream.videoHeight;
      canvas.getContext('2d').drawImage(cameraStream,0,0,canvas.width,canvas.height);
      canvas.toBlob(blob=>{ showImagePreview(blob,'camera'); stopCamera(); },'image/jpeg');
    });
  });

  function stopCamera(){
    if(mediaStream){ mediaStream.getTracks().forEach(t=>t.stop()); mediaStream=null; }
    cameraStream.style.display='none'; captureBtn.style.display='none'; cameraBtn.textContent='Use Camera';
  }

  const uploadBox=document.querySelector('.upload-box');
  uploadBox.addEventListener('keydown',e=>{ if(e.key==='Enter'||e.key===' '){ e.preventDefault(); fileInput.click(); } });
  uploadBox.addEventListener('dragover',e=>{ e.preventDefault(); uploadBox.style.borderColor='#e4c1ff'; uploadBox.style.backgroundColor='rgba(255 255 255 /0.18)'; });
  uploadBox.addEventListener('dragleave',e=>{ e.preventDefault(); uploadBox.style.borderColor='#c471f5'; uploadBox.style.backgroundColor='rgba(255 255 255 /0.07)'; });
  uploadBox.addEventListener('drop',e=>{
    e.preventDefault(); uploadBox.style.borderColor='#c471f5'; uploadBox.style.backgroundColor='rgba(255 255 255 /0.07)';
    if(e.dataTransfer.files.length){
      const file=e.dataTransfer.files[0]; if(!file.type.startsWith('image/')){ alert('Upload valid image'); return; }
      fileInput.files=e.dataTransfer.files; stopCamera(); showImagePreview(file);
    }
  });
})();

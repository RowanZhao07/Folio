'use strict';
const apiDialog = $('api-dialog');
const apiForm = $('api-form');
let apiSettings;
let trialController;
let useEnvironmentKey = false;

function clearTrial() {
  trialController?.abort();
  trialController = null;
  $('api-trial-result').hidden = true;
  $('api-trial').textContent = '试读手册';
  $('api-trial').disabled = false;
}

function draftConnection() {
  const body = {enabled:$('api-enabled').checked, base_url:$('api-url').value.trim(),
    model:$('api-model').value.trim(), images:$('api-images').checked};
  if ($('api-key').value) body.key = $('api-key').value;
  if (useEnvironmentKey) body.use_environment_key = true;
  return body;
}

function syncApiForm() {
  const enabled = $('api-enabled').checked;
  $('api-url').required = enabled;
  $('api-model').required = enabled;
  $('api-save').textContent = enabled ? '保存并使用' : '保存配置';
  $('api-key').placeholder = useEnvironmentKey ? '使用本机环境密钥' : apiSettings?.has_key && $('api-url').value.trim() === apiSettings.base_url
    ? '已保存，留空沿用' : '按服务商要求填写';
}

$('api-settings-button').onclick = async () => {
  closeSidebar();
  apiForm.reset();
  useEnvironmentKey = false;
  $('api-environment').hidden = true;
  $('api-trial').hidden = true;
  $('api-error').hidden = true;
  $('api-save').disabled = true;
  apiDialog.showModal();
  try {
    apiSettings = await api('/api/settings/connection');
    $('api-url').value = apiSettings.base_url;
    $('api-model').value = apiSettings.model;
    $('api-images').checked = apiSettings.images;
    $('api-enabled').checked = apiSettings.enabled;
    $('api-environment').hidden = !apiSettings.environment;
    $('api-trial').hidden = !apiSettings.trial;
    syncApiForm();
    $('api-save').disabled = false;
  } catch (error) {
    $('api-error').textContent = error.message;
    $('api-error').hidden = false;
  }
};
$('api-enabled').onchange = syncApiForm;
$('api-url').oninput = $('api-key').oninput = () => { useEnvironmentKey = false; syncApiForm(); };
$('api-environment').onclick = () => {
  clearTrial();
  const preset = apiSettings.environment;
  if ($('api-url').value.trim() !== preset.base_url) $('api-model').value = preset.model;
  $('api-url').value = preset.base_url;
  $('api-key').value = '';
  useEnvironmentKey = true;
  $('api-error').hidden = true;
  syncApiForm();
  $('api-model').focus();
};
apiDialog.addEventListener('close', () => { clearTrial(); $('api-key').value = ''; });
apiForm.addEventListener('input', () => { clearTrial(); $('api-error').hidden = true; });

$('api-trial').onclick = async () => {
  const body = draftConnection();
  if (!body.base_url || !body.model || !$('api-url').checkValidity()) {
    $('api-error').textContent = '请先填写有效的接口地址和模型名称。';
    $('api-error').hidden = false;
    return;
  }
  clearTrial();
  const controller = new AbortController();
  trialController = controller;
  $('api-error').hidden = true;
  $('api-trial').disabled = true;
  $('api-trial').textContent = '试读中…';
  try {
    const result = await api('/api/settings/connection/trial', {method:'POST', body:JSON.stringify(body), signal:controller.signal});
    if (controller.signal.aborted) return;
    $('api-trial-question').textContent = result.question;
    $('api-trial-model').textContent = result.model ? '接口返回模型　' + result.model : '';
    $('api-trial-answer').innerHTML = markdown(result.answer);
    const sample = apiSettings.trial;
    $('api-trial-page').href = '/api/manuals/' + encodeURIComponent(sample.manual_id) + '/pdf#page=' + sample.page;
    $('api-trial-result').hidden = false;
    $('api-trial-result').scrollIntoView({block:'nearest'});
  } catch (error) {
    if (!controller.signal.aborted) {
      $('api-error').textContent = error.message;
      $('api-error').hidden = false;
    }
  } finally {
    if (trialController === controller) {
      trialController = null;
      $('api-trial').disabled = false;
      $('api-trial').textContent = '试读手册';
    }
  }
};

apiForm.onsubmit = async event => {
  event.preventDefault();
  clearTrial();
  const body = draftConnection();
  $('api-save').disabled = true;
  $('api-error').hidden = true;
  try {
    await preferenceWrite;
    await api('/api/settings/connection', {method:'PUT', body:JSON.stringify(body)});
    await loadModels();
    apiDialog.close();
    toast(body.enabled ? '已选用 API 模型' : '配置已保存');
  } catch (error) {
    $('api-error').textContent = error.message;
    $('api-error').hidden = false;
  } finally {
    $('api-save').disabled = false;
  }
};

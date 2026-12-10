<script setup lang="ts">
import { onBeforeUnmount, ref } from 'vue'
import { ElMessage } from 'element-plus'
import type { UploadFile } from 'element-plus'

const props = defineProps<{ label?: string; disabled?: boolean }>()
const emit = defineEmits<{ (event: 'change', file: File | null): void }>()

const preview = ref('')
const fileName = ref('')

function revoke() {
  if (preview.value) {
    URL.revokeObjectURL(preview.value)
    preview.value = ''
  }
}

function handleChange(uploadFile: UploadFile) {
  const file = uploadFile.raw
  if (!file) return
  if (!file.type.startsWith('image/')) {
    ElMessage.error('请选择 JPG / PNG / BMP / WebP 图片')
    return
  }
  revoke()
  preview.value = URL.createObjectURL(file)
  fileName.value = file.name
  emit('change', file)
}

function clear() {
  revoke()
  fileName.value = ''
  emit('change', null)
}

onBeforeUnmount(revoke)
</script>

<template>
  <div class="image-picker">
    <el-upload
      drag
      :auto-upload="false"
      :show-file-list="false"
      accept="image/*"
      :disabled="props.disabled"
      :on-change="handleChange"
    >
      <div class="picker-inner">
        <span class="picker-icon">＋</span>
        <div>{{ props.label || '拖拽图片到此处或点击选择' }}</div>
        <small>JPG / PNG / BMP / WebP，最大 10 MiB</small>
      </div>
    </el-upload>
    <div v-if="preview" class="preview">
      <img :src="preview" alt="预览" />
      <div class="preview-meta">
        <span>{{ fileName }}</span>
        <el-button size="small" text type="danger" @click="clear">移除</el-button>
      </div>
    </div>
  </div>
</template>

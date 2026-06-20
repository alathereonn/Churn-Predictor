<script setup>
import { computed, reactive, ref } from 'vue'
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Download,
  RefreshCcw,
  ShieldCheck,
  TrendingUp,
  UserRound
} from '@lucide/vue'
import { algorithms, modelInfo, predictChurn } from './model/predict'

const initialCustomer = {
  age: 0,
  gender: 'Female',
  tenure: 0,
  usageFrequency: 0,
  supportCalls: 0,
  paymentDelay: 0,
  subscriptionType: 'Basic',
  contractLength: 'Monthly',
  totalSpend: 0,
  lastInteraction: 0
}

const customer = reactive({ ...initialCustomer })
const selectedAlgorithm = ref('randomForest')

const options = {
  gender: ['Female', 'Male'],
  subscriptionType: ['Basic', 'Standard', 'Premium'],
  contractLength: ['Monthly', 'Quarterly', 'Annual']
}

const formatPercent = (value) => `${(value * 100).toFixed(2)}%`

const prediction = computed(() => predictChurn(customer, selectedAlgorithm.value))
const score = computed(() => prediction.value.percentage)

const metrics = computed(() => [
  { label: 'Accuracy', value: formatPercent(prediction.value.metrics.accuracy), tone: 'teal' },
  { label: 'Precision', value: formatPercent(prediction.value.metrics.precision), tone: 'coral' },
  { label: 'Recall', value: formatPercent(prediction.value.metrics.recall), tone: 'green' },
  { label: 'F1-score', value: formatPercent(prediction.value.metrics.f1), tone: 'yellow' }
])

const modelRows = computed(() => {
  return algorithms.map((algorithm) => ({
    model: algorithm.label,
    accuracy: algorithm.metrics.accuracy,
    precision: algorithm.metrics.precision,
    recall: algorithm.metrics.recall,
    f1: algorithm.metrics.f1,
    confusionMatrix: algorithm.metrics.confusionMatrix
  }))
})

const risk = computed(() => {
  if (prediction.value.prediction === 1 && score.value >= 70) {
    return {
      label: 'Churn',
      tone: 'high',
      icon: AlertTriangle,
      message: `${prediction.value.algorithm} memprediksi pelanggan ini akan churn. Prioritaskan tindakan retention.`
    }
  }
  if (prediction.value.prediction === 1) {
    return {
      label: 'Churn',
      tone: 'medium',
      icon: TrendingUp,
      message: `${prediction.value.algorithm} memprediksi churn dengan probabilitas sedang. Pantau faktor risiko utamanya.`
    }
  }
  return {
    label: 'Tidak Churn',
    tone: 'low',
    icon: ShieldCheck,
    message: `${prediction.value.algorithm} memprediksi pelanggan ini tidak churn berdasarkan input saat ini.`
  }
})

const drivers = computed(() => {
  const items = [
    { label: 'Support calls', value: customer.supportCalls, impact: Math.max(0, (customer.supportCalls / 10) * 100) },
    { label: 'Payment delay', value: `${customer.paymentDelay} hari`, impact: Math.max(0, (customer.paymentDelay / 30) * 100) },
    { label: 'Kontrak bulanan', value: customer.contractLength, impact: customer.contractLength === 'Monthly' ? 78 : customer.contractLength === 'Quarterly' ? 45 : 18 },
    { label: 'Usage rendah', value: `${customer.usageFrequency}x`, impact: Math.max(0, ((30 - customer.usageFrequency) / 30) * 100) },
    { label: 'Total spend', value: `$${customer.totalSpend}`, impact: Math.max(0, ((1000 - customer.totalSpend) / 900) * 100) }
  ]

  return items.sort((a, b) => b.impact - a.impact).slice(0, 4)
})

const recommendation = computed(() => {
  if (prediction.value.prediction === 1 && score.value >= 70) {
    return ['Hubungi pelanggan dalam 24 jam', 'Tawarkan paket kontrak lebih panjang', 'Audit tiket support terakhir']
  }
  if (prediction.value.prediction === 1) {
    return ['Kirim promo loyalitas terarah', 'Pantau pembayaran berikutnya', 'Dorong penggunaan fitur utama']
  }
  return ['Pertahankan komunikasi berkala', 'Tawarkan upgrade saat usage naik', 'Jaga kualitas support']
})

const circumference = 2 * Math.PI * 76
const gaugeOffset = computed(() => circumference - (score.value / 100) * circumference)

const resetForm = () => {
  Object.assign(customer, initialCustomer)
}

const exportSummary = () => {
  const rows = [
    ['Field', 'Value'],
    ['Algorithm', prediction.value.algorithm],
    ['Prediction', prediction.value.label],
    ['Churn Probability', `${score.value}%`],
    ['Accuracy', formatPercent(prediction.value.metrics.accuracy)],
    ['Precision', formatPercent(prediction.value.metrics.precision)],
    ['Recall', formatPercent(prediction.value.metrics.recall)],
    ['F1-score', formatPercent(prediction.value.metrics.f1)],
    ['Age', customer.age],
    ['Gender', customer.gender],
    ['Tenure', customer.tenure],
    ['Usage Frequency', customer.usageFrequency],
    ['Support Calls', customer.supportCalls],
    ['Payment Delay', customer.paymentDelay],
    ['Subscription Type', customer.subscriptionType],
    ['Contract Length', customer.contractLength],
    ['Total Spend', customer.totalSpend],
    ['Last Interaction', customer.lastInteraction]
  ]

  const csv = rows.map((row) => row.join(',')).join('\n')
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = 'customer-churn-summary.csv'
  link.click()
  URL.revokeObjectURL(url)
}
</script>

<template>
  <main class="app-shell">
    <section class="hero-band">
      <div class="hero-copy">
        <p class="eyebrow">Kelompok 7 - Machine Learning</p>
        <h1>Customer Churn Predictor</h1>
        <p class="lead">Prediksi churn pelanggan berdasarkan dataset SaaS/Telco.</p>
      </div>
      <div class="hero-summary" aria-label="Ringkasan dataset">
        <div>
          <span>Rows</span>
          <strong>{{ modelInfo.sourceRows.toLocaleString('id-ID') }}</strong>
        </div>
        <div>
          <span>Features</span>
          <strong>10</strong>
        </div>
        <div>
          <span>Target</span>
          <strong>Churn</strong>
        </div>
      </div>
    </section>

    <section class="workspace-grid">
      <form class="panel input-panel" @submit.prevent>
        <div class="panel-heading">
          <UserRound :size="20" />
          <div>
            <h2>Profil Pelanggan</h2>
            <p>Model dilatih dari {{ modelInfo.sourceRows.toLocaleString('id-ID') }} baris dataset.</p>
          </div>
        </div>

        <div class="control-grid">
          <label class="field wide">
            <span>Algoritma</span>
            <div class="segmented algorithms">
              <button
                v-for="algorithm in algorithms"
                :key="algorithm.key"
                type="button"
                :class="{ active: selectedAlgorithm === algorithm.key }"
                @click="selectedAlgorithm = algorithm.key"
              >
                {{ algorithm.label }}
              </button>
            </div>
          </label>

          <label class="field">
            <span>Age</span>
            <input v-model.number="customer.age" type="number" min="0" max="65" />
          </label>

          <label class="field">
            <span>Total Spend</span>
            <input v-model.number="customer.totalSpend" type="number" min="0" max="1000" step="1" />
          </label>

          <label class="field wide">
            <span>Gender</span>
            <div class="segmented">
              <button
                v-for="item in options.gender"
                :key="item"
                type="button"
                :class="{ active: customer.gender === item }"
                @click="customer.gender = item"
              >
                {{ item }}
              </button>
            </div>
          </label>

          <label class="field wide">
            <span>Subscription Type</span>
            <div class="segmented">
              <button
                v-for="item in options.subscriptionType"
                :key="item"
                type="button"
                :class="{ active: customer.subscriptionType === item }"
                @click="customer.subscriptionType = item"
              >
                {{ item }}
              </button>
            </div>
          </label>

          <label class="field wide">
            <span>Contract Length</span>
            <div class="segmented">
              <button
                v-for="item in options.contractLength"
                :key="item"
                type="button"
                :class="{ active: customer.contractLength === item }"
                @click="customer.contractLength = item"
              >
                {{ item }}
              </button>
            </div>
          </label>

          <label class="slider-field">
            <span>Tenure <b>{{ customer.tenure }} bulan</b></span>
            <div class="range-control">
              <input v-model.number="customer.tenure" type="range" min="0" max="60" />
              <input v-model.number="customer.tenure" class="range-number" type="number" min="0" max="60" />
            </div>
          </label>

          <label class="slider-field">
            <span>Usage Frequency <b>{{ customer.usageFrequency }}x</b></span>
            <div class="range-control">
              <input v-model.number="customer.usageFrequency" type="range" min="0" max="30" />
              <input v-model.number="customer.usageFrequency" class="range-number" type="number" min="0" max="30" />
            </div>
          </label>

          <label class="slider-field">
            <span>Support Calls <b>{{ customer.supportCalls }}</b></span>
            <div class="range-control">
              <input v-model.number="customer.supportCalls" type="range" min="0" max="10" />
              <input v-model.number="customer.supportCalls" class="range-number" type="number" min="0" max="10" />
            </div>
          </label>

          <label class="slider-field">
            <span>Payment Delay <b>{{ customer.paymentDelay }} hari</b></span>
            <div class="range-control">
              <input v-model.number="customer.paymentDelay" type="range" min="0" max="30" />
              <input v-model.number="customer.paymentDelay" class="range-number" type="number" min="0" max="30" />
            </div>
          </label>

          <label class="slider-field">
            <span>Last Interaction <b>{{ customer.lastInteraction }} hari</b></span>
            <div class="range-control">
              <input v-model.number="customer.lastInteraction" type="range" min="0" max="30" />
              <input v-model.number="customer.lastInteraction" class="range-number" type="number" min="0" max="30" />
            </div>
          </label>
        </div>

        <div class="form-actions">
          <button type="button" class="ghost-button" @click="resetForm">
            <RefreshCcw :size="16" />
            Reset
          </button>
          <button type="button" class="primary-button" @click="exportSummary">
            <Download :size="16" />
            Export
          </button>
        </div>
      </form>

      <section class="panel result-panel">
        <div class="panel-heading">
          <component :is="risk.icon" :size="20" />
          <div>
            <h2>Hasil Prediksi</h2>
            <p>{{ prediction.algorithm }} dari dataset asli.</p>
          </div>
        </div>

        <div class="gauge-wrap" :class="risk.tone">
          <svg class="gauge" viewBox="0 0 190 190" role="img" aria-label="Persentase risiko churn">
            <circle class="track" cx="95" cy="95" r="76" />
            <circle class="progress" cx="95" cy="95" r="76" :stroke-dasharray="circumference" :stroke-dashoffset="gaugeOffset" />
          </svg>
          <div class="gauge-copy">
            <strong>{{ score }}%</strong>
            <span>{{ prediction.label }}</span>
          </div>
        </div>

        <p class="risk-message">{{ risk.message }}</p>

        <div class="driver-list">
          <div v-for="item in drivers" :key="item.label" class="driver-row">
            <div>
              <span>{{ item.label }}</span>
              <b>{{ item.value }}</b>
            </div>
            <meter min="0" max="100" :value="item.impact"></meter>
          </div>
        </div>

        <div class="recommendations">
          <h3>Action Plan</h3>
          <ul>
            <li v-for="item in recommendation" :key="item">
              <CheckCircle2 :size="16" />
              {{ item }}
            </li>
          </ul>
        </div>
      </section>
    </section>

    <section class="model-section">
      <div class="section-title">
        <BarChart3 :size="20" />
        <h2>Evaluasi Model dari Dataset</h2>
      </div>

      <div class="metric-grid">
        <article v-for="metric in metrics" :key="metric.label" class="metric-card" :class="metric.tone">
          <span>{{ metric.label }}</span>
          <strong>{{ metric.value }}</strong>
          <small>{{ prediction.algorithm }}</small>
        </article>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Accuracy</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-score</th>
              <th>TN</th>
              <th>FP</th>
              <th>FN</th>
              <th>TP</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in modelRows" :key="row.model">
              <td>{{ row.model }}</td>
              <td>{{ row.accuracy.toFixed(4) }}</td>
              <td>{{ row.precision.toFixed(4) }}</td>
              <td>{{ row.recall.toFixed(4) }}</td>
              <td>{{ row.f1.toFixed(4) }}</td>
              <td>{{ row.confusionMatrix.tn }}</td>
              <td>{{ row.confusionMatrix.fp }}</td>
              <td>{{ row.confusionMatrix.fn }}</td>
              <td>{{ row.confusionMatrix.tp }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </main>
</template>

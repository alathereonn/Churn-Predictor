import fs from 'node:fs'
import path from 'node:path'

const root = process.cwd()
const trainPath = path.join(root, 'data', 'customer_churn_dataset-training-master.csv')
const testPath = path.join(root, 'data', 'customer_churn_dataset-testing-master.csv')
const outDir = path.join(root, 'src', 'model')
const outPath = path.join(outDir, 'churn-models.json')

const numericFeatures = [
  'Age',
  'Tenure',
  'Usage Frequency',
  'Support Calls',
  'Payment Delay',
  'Total Spend',
  'Last Interaction'
]

const categoricalFeatures = {
  Gender: ['Female', 'Male'],
  'Subscription Type': ['Basic', 'Standard', 'Premium'],
  'Contract Length': ['Monthly', 'Quarterly', 'Annual']
}

const vectorFeatures = [
  ...numericFeatures,
  'Gender=Female',
  'Gender=Male',
  'Subscription Type=Basic',
  'Subscription Type=Standard',
  'Subscription Type=Premium',
  'Contract Length=Monthly',
  'Contract Length=Quarterly',
  'Contract Length=Annual'
]

const rng = mulberry32(42)

function mulberry32(seed) {
  return function next() {
    let t = (seed += 0x6d2b79f5)
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function readRows(filePath) {
  const text = fs.readFileSync(filePath, 'utf8').trim()
  const [headerLine, ...lines] = text.split(/\r?\n/)
  const headers = headerLine.split(',')

  return lines
    .map((line) => line.split(','))
    .filter((cols) => cols.length === headers.length && cols.every((value) => value !== ''))
    .map((cols) => {
      const row = {}
      headers.forEach((header, index) => {
        row[header] = cols[index]
      })
      return row
    })
}

function shuffle(items) {
  const copy = [...items]
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1))
    ;[copy[i], copy[j]] = [copy[j], copy[i]]
  }
  return copy
}

function stratifiedSample(rows, limit) {
  if (rows.length <= limit) return shuffle(rows)
  const positives = rows.filter((row) => Number(row.Churn) === 1)
  const negatives = rows.filter((row) => Number(row.Churn) === 0)
  const positiveLimit = Math.round(limit * (positives.length / rows.length))
  const negativeLimit = limit - positiveLimit

  return shuffle([
    ...shuffle(positives).slice(0, positiveLimit),
    ...shuffle(negatives).slice(0, negativeLimit)
  ])
}

function stratifiedSampleItems(items, limit) {
  if (items.length <= limit) return shuffle(items)
  const positives = items.filter((item) => item.y === 1)
  const negatives = items.filter((item) => item.y === 0)
  const positiveLimit = Math.round(limit * (positives.length / items.length))
  const negativeLimit = limit - positiveLimit

  return shuffle([
    ...shuffle(positives).slice(0, positiveLimit),
    ...shuffle(negatives).slice(0, negativeLimit)
  ])
}

function buildStats(rows) {
  const stats = {}
  for (const feature of numericFeatures) {
    const values = rows.map((row) => Number(row[feature]))
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length
    const variance =
      values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / Math.max(values.length - 1, 1)
    stats[feature] = { mean, std: Math.sqrt(variance) || 1 }
  }
  return stats
}

function vectorize(row, stats) {
  const values = []

  for (const feature of numericFeatures) {
    values.push((Number(row[feature]) - stats[feature].mean) / stats[feature].std)
  }

  for (const [feature, categories] of Object.entries(categoricalFeatures)) {
    for (const category of categories) {
      values.push(row[feature] === category ? 1 : 0)
    }
  }

  return values
}

function sigmoid(value) {
  if (value >= 0) {
    const z = Math.exp(-value)
    return 1 / (1 + z)
  }
  const z = Math.exp(value)
  return z / (1 + z)
}

function dot(weights, x) {
  let total = 0
  for (let i = 0; i < weights.length; i += 1) total += weights[i] * x[i]
  return total
}

function trainLogistic(data) {
  const weights = Array(vectorFeatures.length).fill(0)
  let bias = 0
  const positives = data.filter((item) => item.y === 1).length
  const negatives = data.length - positives
  const positiveWeight = data.length / (2 * positives)
  const negativeWeight = data.length / (2 * negatives)

  for (let epoch = 0; epoch < 34; epoch += 1) {
    const learningRate = 0.045 / (1 + epoch * 0.035)
    for (const item of shuffle(data)) {
      const prediction = sigmoid(dot(weights, item.x) + bias)
      const classWeight = item.y === 1 ? positiveWeight : negativeWeight
      const error = (prediction - item.y) * classWeight
      for (let i = 0; i < weights.length; i += 1) {
        weights[i] -= learningRate * (error * item.x[i] + 0.0004 * weights[i])
      }
      bias -= learningRate * error
    }
  }

  return { type: 'logistic_regression', weights, bias }
}

function trainLinearSvm(data) {
  const weights = Array(vectorFeatures.length).fill(0)
  let bias = 0
  const positives = data.filter((item) => item.y === 1).length
  const negatives = data.length - positives
  const positiveWeight = data.length / (2 * positives)
  const negativeWeight = data.length / (2 * negatives)

  for (let epoch = 0; epoch < 28; epoch += 1) {
    const learningRate = 0.025 / (1 + epoch * 0.06)
    for (const item of shuffle(data)) {
      const target = item.y === 1 ? 1 : -1
      const margin = target * (dot(weights, item.x) + bias)
      const classWeight = item.y === 1 ? positiveWeight : negativeWeight
      for (let i = 0; i < weights.length; i += 1) {
        weights[i] *= 1 - learningRate * 0.0005
      }
      if (margin < 1) {
        for (let i = 0; i < weights.length; i += 1) {
          weights[i] += learningRate * classWeight * target * item.x[i]
        }
        bias += learningRate * classWeight * target
      }
    }
  }

  return { type: 'linear_svm', weights, bias }
}

function gini(countPositive, countTotal) {
  if (countTotal === 0) return 0
  const p = countPositive / countTotal
  return 1 - p * p - (1 - p) * (1 - p)
}

function quantileThresholds(values, maxThresholds = 8) {
  if (values.length < 2) return []
  const sorted = [...values].sort((a, b) => a - b)
  const thresholds = new Set()
  for (let i = 1; i <= maxThresholds; i += 1) {
    const index = Math.floor((i / (maxThresholds + 1)) * (sorted.length - 1))
    thresholds.add(Number(sorted[index].toFixed(6)))
  }
  return [...thresholds]
}

function buildTree(data, options, depth = 0) {
  const total = data.length
  const positives = data.reduce((sum, item) => sum + item.y, 0)
  const probability = positives / total

  if (
    depth >= options.maxDepth ||
    total < options.minSamplesSplit ||
    positives === 0 ||
    positives === total
  ) {
    return { leaf: true, probability, samples: total }
  }

  const featureIndices = options.featureSubsample
    ? shuffle([...Array(vectorFeatures.length).keys()]).slice(0, options.featureSubsample)
    : [...Array(vectorFeatures.length).keys()]

  let best = null
  const parentGini = gini(positives, total)

  for (const featureIndex of featureIndices) {
    const thresholds =
      featureIndex < numericFeatures.length
        ? quantileThresholds(data.map((item) => item.x[featureIndex]), options.maxThresholds)
        : [0.5]

    for (const threshold of thresholds) {
      let leftCount = 0
      let leftPositive = 0

      for (const item of data) {
        if (item.x[featureIndex] <= threshold) {
          leftCount += 1
          leftPositive += item.y
        }
      }

      const rightCount = total - leftCount
      if (leftCount < options.minLeaf || rightCount < options.minLeaf) continue

      const rightPositive = positives - leftPositive
      const gain =
        parentGini -
        (leftCount / total) * gini(leftPositive, leftCount) -
        (rightCount / total) * gini(rightPositive, rightCount)

      if (!best || gain > best.gain) {
        best = { featureIndex, threshold, gain }
      }
    }
  }

  if (!best || best.gain <= 0.0001) {
    return { leaf: true, probability, samples: total }
  }

  const left = []
  const right = []
  for (const item of data) {
    if (item.x[best.featureIndex] <= best.threshold) left.push(item)
    else right.push(item)
  }

  return {
    leaf: false,
    featureIndex: best.featureIndex,
    threshold: best.threshold,
    probability,
    samples: total,
    left: buildTree(left, options, depth + 1),
    right: buildTree(right, options, depth + 1)
  }
}

function trainDecisionTree(data) {
  return {
    type: 'decision_tree',
    tree: buildTree(stratifiedSampleItems(data, 48_000), {
      maxDepth: 8,
      minSamplesSplit: 220,
      minLeaf: 90,
      maxThresholds: 9
    })
  }
}

function bootstrap(data, size) {
  const sample = []
  for (let i = 0; i < size; i += 1) {
    sample.push(data[Math.floor(rng() * data.length)])
  }
  return sample
}

function trainRandomForest(data) {
  const trees = []
  const treeCount = 25
  for (let i = 0; i < treeCount; i += 1) {
    const treeData = bootstrap(data, Math.min(data.length, 24_000))
    trees.push(
      buildTree(treeData, {
        maxDepth: 9,
        minSamplesSplit: 180,
        minLeaf: 70,
        maxThresholds: 7,
        featureSubsample: 4
      })
    )
    process.stdout.write(`\rRandom Forest tree ${i + 1}/${treeCount}`)
  }
  process.stdout.write('\n')

  return { type: 'random_forest', trees }
}

function predictTree(tree, x) {
  let node = tree
  while (!node.leaf) {
    node = x[node.featureIndex] <= node.threshold ? node.left : node.right
  }
  return node.probability
}

function predictModel(model, x) {
  if (model.type === 'logistic_regression') {
    return sigmoid(dot(model.weights, x) + model.bias)
  }
  if (model.type === 'linear_svm') {
    return sigmoid(dot(model.weights, x) + model.bias)
  }
  if (model.type === 'decision_tree') {
    return predictTree(model.tree, x)
  }
  return model.trees.reduce((sum, tree) => sum + predictTree(tree, x), 0) / model.trees.length
}

function evaluate(model, rows, stats) {
  let tp = 0
  let tn = 0
  let fp = 0
  let fn = 0

  for (const row of rows) {
    const y = Number(row.Churn)
    const probability = predictModel(model, vectorize(row, stats))
    const prediction = probability >= 0.5 ? 1 : 0
    if (prediction === 1 && y === 1) tp += 1
    else if (prediction === 0 && y === 0) tn += 1
    else if (prediction === 1 && y === 0) fp += 1
    else fn += 1
  }

  const accuracy = (tp + tn) / (tp + tn + fp + fn)
  const precision = tp / Math.max(tp + fp, 1)
  const recall = tp / Math.max(tp + fn, 1)
  const f1 = (2 * precision * recall) / Math.max(precision + recall, 1e-9)

  return { accuracy, precision, recall, f1, confusionMatrix: { tn, fp, fn, tp } }
}

console.log('Reading datasets...')
const rows = [...readRows(trainPath), ...readRows(testPath)]
const cleanRows = rows.filter((row) => row.Churn === '0' || row.Churn === '1' || row.Churn === '0.0' || row.Churn === '1.0')
const stats = buildStats(cleanRows)
const shuffled = shuffle(cleanRows)
const testRows = shuffled.slice(0, 22_000)
const trainRows = shuffled.slice(22_000)
const sampledRows = stratifiedSample(trainRows, 62_000)
const trainingData = sampledRows.map((row) => ({
  x: vectorize(row, stats),
  y: Number(row.Churn)
}))

console.log(`Rows loaded: ${cleanRows.length}`)
console.log(`Training sample: ${trainingData.length}`)
console.log(`Evaluation sample: ${testRows.length}`)

console.log('Training Logistic Regression...')
const logisticRegression = trainLogistic(trainingData)

console.log('Training SVM...')
const svm = trainLinearSvm(trainingData)

console.log('Training Decision Tree...')
const decisionTree = trainDecisionTree(trainingData)

console.log('Training Random Forest...')
const randomForest = trainRandomForest(trainingData)

const models = {
  logisticRegression,
  randomForest,
  svm,
  decisionTree
}

const metrics = Object.fromEntries(
  Object.entries(models).map(([key, model]) => [key, evaluate(model, testRows, stats)])
)

const artifact = {
  generatedAt: new Date().toISOString(),
  sourceRows: cleanRows.length,
  trainingRows: trainingData.length,
  features: {
    numeric: numericFeatures,
    categorical: categoricalFeatures,
    vector: vectorFeatures,
    stats
  },
  algorithms: {
    logisticRegression: 'Logistic Regression',
    randomForest: 'Random Forest',
    svm: 'Support Vector Machine',
    decisionTree: 'Decision Tree'
  },
  models,
  metrics
}

fs.mkdirSync(outDir, { recursive: true })
fs.writeFileSync(outPath, `${JSON.stringify(artifact)}\n`)
console.log(`Saved ${path.relative(root, outPath)}`)

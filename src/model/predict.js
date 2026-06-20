import artifact from './churn-models.json'

const algorithmOrder = ['randomForest', 'svm', 'decisionTree', 'logisticRegression']

export const algorithms = algorithmOrder.map((key) => ({
  key,
  label: artifact.algorithms[key],
  metrics: artifact.metrics[key]
}))

export const modelInfo = {
  generatedAt: artifact.generatedAt,
  sourceRows: artifact.sourceRows,
  trainingRows: artifact.trainingRows,
  features: artifact.features
}

const numericMap = {
  Age: 'age',
  Tenure: 'tenure',
  'Usage Frequency': 'usageFrequency',
  'Support Calls': 'supportCalls',
  'Payment Delay': 'paymentDelay',
  'Total Spend': 'totalSpend',
  'Last Interaction': 'lastInteraction'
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
  return weights.reduce((sum, weight, index) => sum + weight * x[index], 0)
}

function vectorize(input) {
  const values = []

  for (const feature of artifact.features.numeric) {
    const field = numericMap[feature]
    const value = Number(input[field])
    const stats = artifact.features.stats[feature]
    values.push((value - stats.mean) / stats.std)
  }

  for (const [feature, categories] of Object.entries(artifact.features.categorical)) {
    const value =
      feature === 'Gender'
        ? input.gender
        : feature === 'Subscription Type'
          ? input.subscriptionType
          : input.contractLength

    for (const category of categories) {
      values.push(value === category ? 1 : 0)
    }
  }

  return values
}

function predictTree(tree, x) {
  let node = tree
  while (!node.leaf) {
    node = x[node.featureIndex] <= node.threshold ? node.left : node.right
  }
  return node.probability
}

function predictProbability(model, x) {
  if (model.type === 'logistic_regression') return sigmoid(dot(model.weights, x) + model.bias)
  if (model.type === 'linear_svm') return sigmoid(dot(model.weights, x) + model.bias)
  if (model.type === 'decision_tree') return predictTree(model.tree, x)

  return model.trees.reduce((sum, tree) => sum + predictTree(tree, x), 0) / model.trees.length
}

export function predictChurn(input, algorithmKey) {
  const model = artifact.models[algorithmKey]
  const probability = predictProbability(model, vectorize(input))
  const prediction = probability >= 0.5 ? 1 : 0

  return {
    algorithm: artifact.algorithms[algorithmKey],
    probability,
    percentage: Math.round(probability * 100),
    prediction,
    label: prediction === 1 ? 'Churn' : 'Tidak Churn',
    metrics: artifact.metrics[algorithmKey]
  }
}

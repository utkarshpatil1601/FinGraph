async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, {
      headers: { Accept: "application/json", ...options.headers },
      ...options,
    });
  } catch {
    throw new Error(
      "API server is unreachable. Start the FinGraph backend and retry."
    );
  }

  const body = await response.json().catch(() => null);
  if (!response.ok) {
    if (response.status >= 500) {
      throw new Error(
        `Backend error (${response.status}). Check the API and database configuration.`
      );
    }
    const detail =
      typeof body?.detail === "string"
        ? body.detail
        : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return body;
}

function jsonOptions(method, payload) {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  };
}

// Health & Auth
export function getDatabaseHealth() {
  return request("/api/v1/health/database");
}

export function loginUser(username, password = "") {
  return request("/api/v1/auth/login", jsonOptions("POST", { username, password }));
}

// Dashboard
export function getDashboardSummary() {
  return request("/api/v1/dashboard/summary");
}

export function getDashboardAnalytics() {
  return request("/api/v1/dashboard/analytics");
}

// Transactions & GNN Scoring
export function listTransactions({
  offset = 0,
  limit = 50,
  transactionType = "",
  isFraud = "",
  gnnScoreable = "",
  hasAssessment = "",
  search = "",
} = {}) {
  const params = new URLSearchParams({
    offset: String(offset),
    limit: String(limit),
  });
  if (transactionType) params.set("transaction_type", transactionType);
  if (isFraud !== "" && isFraud !== null && isFraud !== undefined) {
    params.set("is_fraud", String(isFraud));
  }
  if (gnnScoreable !== "" && gnnScoreable !== null && gnnScoreable !== undefined) {
    params.set("gnn_scoreable", String(gnnScoreable));
  }
  if (hasAssessment !== "" && hasAssessment !== null && hasAssessment !== undefined) {
    params.set("has_assessment", String(hasAssessment));
  }
  if (search) params.set("search", search);
  return request(`/api/v1/transactions?${params}`);
}

export function getTransaction(transactionId) {
  return request(`/api/v1/transactions/${transactionId}`);
}

export function createTransaction(payload) {
  return request("/api/v1/transactions", jsonOptions("POST", payload));
}

export function assessTransactionWithGnn(transactionId) {
  return request(`/api/v1/transactions/${transactionId}/assess/gnn`, {
    method: "POST",
  });
}

// Accounts
export function listAccounts({ search = "", offset = 0, limit = 50 } = {}) {
  const params = new URLSearchParams({
    offset: String(offset),
    limit: String(limit),
  });
  if (search) params.set("search", search);
  return request(`/api/v1/accounts?${params}`);
}

export function getAccountDetail(accountRef) {
  return request(`/api/v1/accounts/${encodeURIComponent(accountRef)}`);
}

export function getAccountRisk(accountRef) {
  return request(`/api/v1/accounts/${encodeURIComponent(accountRef)}/risk-assessment`);
}

// Graph, GAT Explainability, Rings, Money Flows
export function getAccountGraph(accountRef, limit = 50) {
  return request(
    `/api/v1/graph/account/${encodeURIComponent(accountRef)}?limit=${limit}`
  );
}

export function getGatTransactionExplanation(transactionRef) {
  return request(
    `/api/v1/graph/transaction/${encodeURIComponent(transactionRef)}/gat-explanation`
  );
}

export function getFraudRingCandidates({
  limit = 50,
  minAccounts = 2,
  minInternalTransfers = 0,
} = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    min_accounts: String(minAccounts),
    min_internal_transfers: String(minInternalTransfers),
  });
  return request(`/api/v1/fraud/ring-candidates?${params}`);
}

export function getMoneyFlows(
  accountRef,
  { maxHops = 3, maxStepGap = 24, minTransferAmount = 0, limit = 20 } = {}
) {
  const params = new URLSearchParams({
    max_hops: String(maxHops),
    max_step_gap: String(maxStepGap),
    min_transfer_amount: String(minTransferAmount),
    limit: String(limit),
  });
  return request(
    `/api/v1/graph/account/${encodeURIComponent(accountRef)}/money-flows?${params}`
  );
}

// Alerts
export function listAlerts({
  status = "",
  severity = "",
  offset = 0,
  limit = 50,
} = {}) {
  const params = new URLSearchParams({
    offset: String(offset),
    limit: String(limit),
  });
  if (status) params.set("status", status);
  if (severity) params.set("severity", severity);
  return request(`/api/v1/alerts?${params}`);
}

export function updateAlertStatus(alertId, status) {
  return request(
    `/api/v1/alerts/${alertId}/status`,
    jsonOptions("PATCH", { status })
  );
}

// Cases
export function listCases({
  status = "",
  priority = "",
  decision = "",
  search = "",
  offset = 0,
  limit = 50,
} = {}) {
  const params = new URLSearchParams({
    offset: String(offset),
    limit: String(limit),
  });
  if (status) params.set("status", status);
  if (priority) params.set("priority", priority);
  if (decision) params.set("decision", decision);
  if (search) params.set("search", search);
  return request(`/api/v1/cases?${params}`);
}

export function createCase(payload) {
  return request("/api/v1/cases", jsonOptions("POST", payload));
}

export function getCaseDetail(caseId) {
  return request(`/api/v1/cases/${caseId}`);
}

export function updateCase(caseId, payload) {
  return request(`/api/v1/cases/${caseId}`, jsonOptions("PUT", payload));
}

// Reports
export function listReports(limit = 50) {
  return request(`/api/v1/reports?limit=${limit}`);
}

export function getCaseReport(caseId) {
  return request(`/api/v1/reports/${caseId}`);
}

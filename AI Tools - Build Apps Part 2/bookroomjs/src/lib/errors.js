export class AppError extends Error {
  constructor(status, error, message, validationErrors = null) {
    super(message);
    this.status = status;
    this.error = error;
    this.validationErrors = validationErrors;
  }
}

export class BadRequestError extends AppError {
  constructor(message, validationErrors = null) {
    super(400, 'Bad Request', message, validationErrors);
  }
}

export class NotFoundError extends AppError {
  constructor(message) {
    super(404, 'Not Found', message);
  }
}

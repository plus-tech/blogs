import { NextResponse } from 'next/server';
import { AppError } from './errors.js';
import { formatTimestamp } from './dateUtils.js';

export function handleApiError(err) {
  if (err instanceof AppError) {
    const body = {
      timestamp: formatTimestamp(new Date()),
      status: err.status,
      error: err.error,
      message: err.message,
    };
    if (err.validationErrors) {
      body.validationErrors = err.validationErrors;
    }
    return NextResponse.json(body, { status: err.status });
  }

  return NextResponse.json(
    {
      timestamp: formatTimestamp(new Date()),
      status: 500,
      error: 'Internal Server Error',
      message: err?.message || 'サーバーエラーが発生しました',
    },
    { status: 500 }
  );
}

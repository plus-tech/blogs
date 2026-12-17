import { NextResponse } from 'next/server';
import { handleApiError } from '../../../../lib/apiErrorHandler.js';
import { bookingRepository } from '../../../../lib/bookingRepository.js';
import { createBookingService } from '../../../../lib/bookingService.js';

export const dynamic = 'force-dynamic';

const bookingService = createBookingService(bookingRepository);

export async function GET(request) {
  try {
    const { searchParams } = new URL(request.url);
    const startDate = searchParams.get('startDate');
    const endDate = searchParams.get('endDate');
    const summary = await bookingService.getDailyGuestSummary(startDate, endDate);
    return NextResponse.json(summary);
  } catch (err) {
    return handleApiError(err);
  }
}

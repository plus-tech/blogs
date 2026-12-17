import { NextResponse } from 'next/server';
import { handleApiError } from '../../../lib/apiErrorHandler.js';
import { bookingRepository } from '../../../lib/bookingRepository.js';
import { createBookingService } from '../../../lib/bookingService.js';
import { BadRequestError } from '../../../lib/errors.js';

export const dynamic = 'force-dynamic';

const bookingService = createBookingService(bookingRepository);

export async function GET() {
  try {
    const bookings = await bookingService.getAllBookings();
    return NextResponse.json(bookings);
  } catch (err) {
    return handleApiError(err);
  }
}

export async function POST(request) {
  try {
    let body;
    try {
      body = await request.json();
    } catch {
      throw new BadRequestError('JSONの形式が正しくありません');
    }
    const created = await bookingService.registerBooking(body);
    return NextResponse.json(created, { status: 201 });
  } catch (err) {
    return handleApiError(err);
  }
}

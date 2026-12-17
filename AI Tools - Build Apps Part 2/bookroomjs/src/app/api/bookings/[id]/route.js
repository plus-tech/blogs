import { NextResponse } from 'next/server';
import { handleApiError } from '../../../../lib/apiErrorHandler.js';
import { bookingRepository } from '../../../../lib/bookingRepository.js';
import { createBookingService } from '../../../../lib/bookingService.js';

export const dynamic = 'force-dynamic';

const bookingService = createBookingService(bookingRepository);

export async function DELETE(_request, context) {
  try {
    const params = await Promise.resolve(context.params);
    await bookingService.deleteBooking(params.id);
    return new NextResponse(null, { status: 204 });
  } catch (err) {
    return handleApiError(err);
  }
}
